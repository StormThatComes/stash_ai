import pytest

from benchmarks.replay_checks import controls
from benchmarks.replay_body_checkpoint import run
from stash_ai.recognition.database import FaceDatabase
from stash_ai.recognition.review_history import recording, phase
from tests.test_extended_review import Catalogue, example, export


def test_constraints_check_each_physical_sample_once_even_for_group_zero():
    groups = dict(a=0,b=1)
    actual = dict(a='one',b='two',face='one',body='one',absent=None)
    scenes = dict.fromkeys(actual,'12')
    goals = dict(complete_cast=[dict(scene='12',maximum=1)],
                 observation_exclusions=[dict(group=0,physical_sample=['face','body']),
                                         dict(group=0,physical_sample=['absent']),
                                         dict(group=1,physical_sample=['withdrawn'])],
                 positive_observations=[dict(group=1,physical_sample=['face'])],
                 scene_exclusions=[dict(group=1,scene='12')])
    detail = controls(groups,actual,goals,scenes)
    assert detail['observation_exclusions']==dict(total=3,missing=1,unassigned=1,
        unresolved_group=0,assigned_to_group=1,assigned_elsewhere=0)
    assert detail['positive_observations']['assigned_elsewhere']==1
    assert detail['scene_exclusions']['violations']==1
    assert detail['complete_cast']==dict(total=1,over_limit=1)
    assert detail['assigned_labelled']==2
    assert controls(groups,dict(actual,a=None),goals,scenes)['observation_exclusions']['unresolved_group']==1


def test_checkpoint_uses_only_pre_body_faces_and_rejects_missing_history(tmp_path):
    cfg, plan = example(tmp_path)
    missing = tmp_path/'missing.zip'
    export(cfg,Catalogue(cfg).context,plan,missing,mode='replay')
    with pytest.raises(ValueError,match='checkpoint'):
        run(missing)
    with FaceDatabase(cfg.database) as state:
        db=state.connection
        selected=[dict(scan=s,scene=k) for s,k in db.execute('SELECT id,scene FROM scans')]
        key=state.start_run('scope',[],{})
        with recording(True,state,key,selected,cfg):
            phase('before_body',db)
            db.execute("UPDATE candidates SET person=NULL,status='withheld'")
            db.execute('DELETE FROM members')
            phase('after_body',db)
            db.rollback()
        state.progress(key,'rebuild',dict(selection=selected))
        db.commit()
    path = tmp_path/'test.zip'
    export(cfg,Catalogue(cfg).context,plan,path,mode='replay')
    before=cfg.database.read_bytes()
    result=run(path)
    assert result['face_decisions']['accepted']==12
    assert result['replayed']['assigned']==12
    assert result['replayed']['controls']['labelled']==12
    assert before==cfg.database.read_bytes()


def test_missing_and_split_sources_are_not_solved_by_abstaining_or_counting_rows():
    groups = dict(a=0, b=0, c=0, d=1, e=2, f=2, g=1)
    original = dict(a='A', b='A', c='C', d='D', e='E', f='E', g='G')
    actual = dict(a='x', b=None, c='x', d='x', e='y', f='z', g=None)
    scenes = dict(a='1', b='2', c='1', d='2', e='3', f='3', g='4')
    result = controls(groups, actual, {}, scenes, original=original)
    assert result['labelled_scenes'] == dict(total=5, covered=3, missing_metadata=0)
    assert result['per_group'][0] == dict(group=0, labelled=3, assigned=2, owners=1, scenes=2, covered_scenes=1)
    fragments = result['original_fragments']
    assert fragments['total'] == 5 and fragments['missing'] == fragments['split'] == 1
    assert fragments['same_group'] == dict(total=2, joined=1, separated=0, unresolved=1)
    assert fragments['different_group'] == dict(total=8, joined=2, separated=0, unresolved=6)
    assert 'A' not in str(fragments)


def test_fragment_controls_match_enumeration_with_split_labels():
    from itertools import combinations
    from random import Random
    from benchmarks.replay_checks import fragments
    rng = Random(21)
    for _ in range(50):
        labels = {i:rng.randrange(4) for i in range(25)}
        original = {i:rng.randrange(1,8) for i in labels}
        current = {i:rng.randrange(4) for i in labels}
        result = fragments(labels, original, current)
        sources = {}
        for i in labels:
            values = sources.setdefault((labels[i],original[i]), set())
            if current[i]:
                values.add(current[i])
        for a,b in combinations(sources,2):
            field = 'same_group' if a[0]==b[0] else 'different_group'
            outcome = ('unresolved' if len(sources[a]) != 1 or len(sources[b]) != 1 else
                       'joined' if sources[a] == sources[b] else 'separated')
            result[field]['total'] -= 1
            result[field][outcome] -= 1
        assert not any(result['same_group'].values()) and not any(result['different_group'].values())

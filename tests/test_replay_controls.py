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

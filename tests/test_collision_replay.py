import json
from zipfile import ZipFile

import pytest

from benchmarks.collision_replay import select, outcome, omit_auxiliary
from benchmarks.replay_body_exclusions import _snapshot
from stash_ai.recognition.builder_review import review
from stash_ai.recognition.builder_labels import freeze
from stash_ai.recognition.database import FaceDatabase
from stash_ai.recognition.goal_builder_catalogue import Catalogue
from stash_ai.recognition.goal_builder_plan import Group, Plan
from tests.test_recognition_observation_exclusions import linked_fixture


def test_prior_exclusions_include_linked_sample_without_changing_labels(tmp_path):
    cfg, faces, bodies, _ = linked_fixture(tmp_path)
    cat = Catalogue(cfg)
    draft = Plan(groups=[Group(['900'], exclude=[faces[0]])])
    path = tmp_path / 'prior.json'
    draft.save(path, cat.context, fingerprints=freeze(draft, cat))
    current = Group(['900'])
    rows = review(cat, current, previous=path)
    assert {r[5] for r in rows if 'prior review' in r[7]} == {faces[0], bodies[0][0]}
    assert not any(r[6] for r in rows) and not current.exclude
    draft.save(path, cat.context, fingerprints={faces[0]: ['1', 123, 'unknown']})
    assert not any('prior review' in r[7] for r in review(cat, current, previous=path))


def test_variant_omits_only_body_in_private_copy(tmp_path):
    cfg, faces, bodies, _ = linked_fixture(tmp_path)
    original = cfg.database.read_bytes()
    path = tmp_path / 'copy.db'
    _snapshot(cfg.database, path)
    with FaceDatabase(path) as state:
        db = state.connection
        omit_auxiliary(db, bodies[0][0])
        assert db.execute('SELECT rejected FROM body_observations WHERE id=?', (bodies[0][0],)).fetchone()[0]
        assert not db.execute('SELECT rejected FROM observations WHERE id=?', (faces[0],)).fetchone()[0]
    assert cfg.database.read_bytes() == original


@pytest.mark.parametrize('case', ['sole', 'face_contradiction', 'multiple', 'anchor'])
def test_only_single_auxiliary_and_no_other_veto(tmp_path, case):
    path = tmp_path / 'report.zip'
    with ZipFile(path, 'w') as archive:
        example = dict(scene='1', cue=4, bodies=['x','y'])
        proof = dict(blockers=['person_copresence'], same_cue_examples=[example])
        if case == 'multiple':
            proof['same_cue_examples'].append(example)
        if case == 'face_contradiction':
            proof['blockers'].append(case)
        archive.writestr('pairs.jsonl', json.dumps(dict(people=['a','b'], body_global=proof)))
        archive.writestr('observations.jsonl', '\n'.join(json.dumps(dict(scene='1', cue=4, member=m,
            id=o, kind='body', decision=dict(role='anchor' if case == 'anchor' else 'auxiliary')))
            for o,m in zip('xy','ab')))
    with ZipFile(path) as archive:
        if case != 'sole':
            with pytest.raises(ValueError):
                select(archive, 'x')
        else:
            expected = select(archive, 'x')
            result = outcome(expected, 'x', dict(x=dict(owner=None), y=dict(owner='b')))
            assert result['veto_retained'] and result['peer_unchanged']


def test_control_rebuild_compares_both_owners_outside_disputed_cue(tmp_path):
    from tests.test_recognition_body_global import configured, scene, rebuild
    from benchmarks.replay_body_exclusions import trial, key, obs, person
    cfg = configured(tmp_path)
    settings = cfg.data['sapiensid']
    settings['global_matching'].update(match_threshold=.35, cohesion_threshold=.30, min_support=2)
    settings['identities'].update(min_support=2, attach_min_support=2, match_threshold=.90, cohesion_threshold=.8)
    with FaceDatabase(cfg.database) as state:
        db = state.connection
        item, ids = scene(db, cfg, vectors=[[1,0]]*4 + [[.6,.8]]*4, times=[0,1,2,3,3,4,5,6])
        db.execute("UPDATE body_observations SET quality=json_set(quality,'$.quality.query_only',json('true')) "
                   "WHERE id=?", (ids[4],))
        db.commit()
        rebuild(state, [item], cfg, {item['scan']: []})
        rows = [dict(id=obs(oid), scene='1', cue=3, kind='body', member=person(p), decision=dict(role=role))
                for oid,p,role in db.execute('SELECT b.id,m.person,m.role FROM body_observations b '
                                              'JOIN body_members m ON m.observation=b.id WHERE b.cue=3')]
    path = tmp_path / 'collision.zip'
    with ZipFile(path, 'w') as archive:
        archive.writestr('goals.json', '{}')
        archive.writestr('scenes.json', json.dumps([dict(scan=key('s',item['scan']))]))
        archive.writestr('observations.jsonl', '\n'.join(map(json.dumps,rows)))
        example = dict(scene='1', cue=3, bodies=[r['id'] for r in rows])
        proof = dict(blockers=['person_copresence'], same_cue_examples=[example])
        archive.writestr('pairs.jsonl', json.dumps(dict(people=[r['member'] for r in rows], body_global=proof)))
    original = cfg.database.read_bytes()
    result = trial(cfg, path, collision=obs(ids[4]))
    assert cfg.database.read_bytes() == original and result['control']['changed'] == 0
    assert result['collision']['peer_unchanged'] and result['collision']['veto_retained']
    assert len(result['assignments']) == 2 and result['lost'] == 1
    for item in result['assignments']:
        votes = item['outside_cue']
        assert len(votes) == 2 and all(v['support'] == 3 for v in votes)
        assert max(votes, key=lambda v: v['mean'])['owner'] == item['owner']
    assert not any(i in json.dumps(result) for i in ids)

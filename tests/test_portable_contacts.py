import json
from zipfile import ZipFile

import pytest

from stash_ai.recognition.contact_face_evidence import VERSION, measure, retained
from stash_ai.recognition.database import FaceDatabase, encoded
from stash_ai.recognition.portable_contacts import recover_legacy
from stash_ai.recognition.portable_inputs import measurements
from stash_ai.recognition.portable_replay import sandbox
from tests.test_extended_review import Catalogue, export, Plan
from tests.test_recognition_contact_faces import LEFT, RIGHT, pose, setup_scene
from tests.test_recognition_body_identity import configuration
from tests.test_recognition_goal_builder import masked_fixture


def test_replay_preserves_contact_links_and_stale_veto_without_internal_ids(tmp_path):
    cfg, faces, bodies, _ = masked_fixture(tmp_path)
    with FaceDatabase(cfg.database) as state, state.connection as db:
        db.execute("""UPDATE observations SET quality=json_set(quality,'$.rotated_head_source',?,
            '$.source_cue',5,'$.source_gap',json('false')) WHERE id=?""",(bodies[0][0],faces[0]))
        for oid in bodies[0][:2]:
            proof = dict(version=VERSION, face=faces[0], reason='same_frame_head_torso',
                         confirmed=True, peers=[dict(observation=bodies[0][2])])
            db.execute("UPDATE body_observations SET quality=json_set(quality, "
                       "'$.quality.contact_face_evidence',json(?)) WHERE id=?", (encoded(proof),oid))
    plan = Plan()
    plan.add_members(['900','901'])
    path = tmp_path/'seed.zip'
    export(cfg,Catalogue(cfg).context,plan,path,mode='replay')
    with ZipFile(path) as z:
        seed = z.read('replay/measurements.jsonl')
        assert all(i.encode() not in seed for i in [*faces, *bodies[0]])
    with sandbox(path) as (state, _, tokens, _):
        from stash_ai.recognition.fragmentation_records import obs
        ids = {token:oid for oid,token in tokens.items()}
        raw, = state.connection.execute('SELECT quality FROM observations WHERE id=?',(ids[obs(faces[0])],)).fetchone()
        context=json.loads(raw)
        assert context['rotated_head_source']==ids[obs(bodies[0][0])]
        assert context['source_cue']==5 and context['source_gap'] is False
        for i in (0,1):
            row = dict(state.connection.execute('SELECT face,quality FROM body_observations WHERE id=?',
                                                (ids[obs(bodies[0][i])],)).fetchone())
            quality = json.loads(row['quality'])['quality']
            proof = retained(row, quality)
            if i:
                assert proof['reason'] == 'linked_face_changed'
            else:
                assert proof['confirmed'] and proof['face'] == ids[obs(faces[0])]
                assert proof['peers'][0]['observation'] == ids[obs(bodies[0][2])]


@pytest.mark.parametrize('kind',['unique','rival','other_cue','unverified','already_measured'])
def test_legacy_recheck_only_nominates_unique_same_cue_links(tmp_path,kind):
    from stash_ai.recognition.portable_contacts import legacy_head_checks
    cfg=configuration(tmp_path)
    with FaceDatabase(cfg.database) as state, state.connection as db:
        _,ids=setup_scene(db,cfg,[LEFT,RIGHT],['0','0' if kind=='rival' else '1'])
        q=dict(rotated_face_checked=int(kind!='unverified'),quality=dict(detected_people=2))
        if kind=='already_measured':
            q['quality']['contact_face_evidence']=dict(version='future')
        db.execute('UPDATE body_observations SET quality=? WHERE id=?',(encoded(q),ids[0]))
        if kind=='other_cue':
            db.execute("UPDATE observations SET cue=1 WHERE id='0'")
        legacy_head_checks(db)
        raw,=db.execute("SELECT quality FROM observations WHERE id='0'").fetchone()
        assert json.loads(raw).get('replay_head_check')==(ids[0] if kind=='unique' else None)


@pytest.mark.parametrize('case', ['match','changed','incomplete','unknown_version'])
def test_legacy_proof_requires_complete_cue_and_reproduction(tmp_path,case):
    cfg = configuration(tmp_path)
    with FaceDatabase(cfg.database) as state, state.connection as db:
        _, ids = setup_scene(db,cfg,[LEFT,RIGHT],['0','1'])
        people = [pose(LEFT),pose(RIGHT)]
        raw = measure(LEFT,people[0],people,face_id='0',faces=[LEFT,RIGHT])
        old = measurements(raw)
        assert 'version' not in old and 'face' not in old
        if case == 'changed':
            old['head_error'] = .75
        if case == 'unknown_version':
            old['version'] = 'future'
        q = dict(contact_face_evidence=old, detected_people=3 if case=='incomplete' else 2)
        db.execute('UPDATE body_observations SET quality=? WHERE id=?', (encoded(dict(quality=q)),ids[0]))
        recover_legacy(db,cfg)
        saved = json.loads(db.execute('SELECT quality FROM body_observations WHERE id=?',
                                      (ids[0],)).fetchone()[0])['quality']['contact_face_evidence']
        if case == 'match':
            assert saved['version'] == VERSION and saved['face'] == '0'
            assert saved['reason'] == raw['reason']
        else:
            assert saved == old

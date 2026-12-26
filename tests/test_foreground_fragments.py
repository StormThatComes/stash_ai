import json

import pytest

from stash_ai.recognition.body_identity import policy
from stash_ai.recognition.database import FaceDatabase, encoded
from stash_ai.recognition.foreground_scenes import reconcile
from tests.test_foreground_scenes import configured_cohort, scene
from tests.test_foreground_identity import sample, change


def fragment(db, cfg, key, count, *, bad=None):
    item, ids = scene(db, cfg, key, vectors=[[1, 0]] * count)
    db.execute("INSERT INTO people VALUES (?,?,?,0,NULL,?)", (key, 'scope', 'ns', 'ref:' + key))
    for i, oid in enumerate(ids):
        row, d = sample(i, name=oid, person=key)
        change(row, frame_signature='30' * 48)
        if bad == 'camera':
            change(row, frame_signature='70' * 48)
        if bad == 'size':
            change(row, frame_size=[500, 300])
        if bad == 'missing':
            change(row, frame_signature=None)
        if i == 0 and bad == 'duplicate':
            change(row, pixel_digest='repeat')
        if bad == 'contaminated':
            change(row, contact_review=dict(signals=['extra_head']))
        if bad == 'occupied':
            d.update(contested_by='someone')
        db.execute('UPDATE body_observations SET geometry=?,quality=? WHERE id=?',
                   (row['geometry'], row['quality'], oid))
        db.execute("INSERT INTO body_members VALUES (?,?,'auxiliary','provisional',?,?)",
                   (oid, key, 'stale' if bad == 'stale' else policy(cfg), encoded(d)))
    return item, ids


@pytest.mark.parametrize('bad', [None, 'stale', 'occupied', 'contaminated', 'duplicate', 'competing',
                                 'too_few', 'disabled', 'budget', 'plan', 'both', 'camera', 'size', 'missing'])
def test_attachment_needs_unique_independent_views_without_aliasing(tmp_path, bad):
    cfg = configured_cohort(tmp_path)
    if bad == 'budget':
        cfg.data['sapiensid']['execution']['reference_bytes'] = 1
    if bad == 'plan':
        cfg.data['sapiensid']['execution']['plan_bytes'] = 1
    if bad == 'disabled':
        cfg.data['sapiensid']['global_matching']['enabled'] = False
    with FaceDatabase(cfg.database) as state:
        db = state.connection
        a, ids = fragment(db, cfg, '1', 1 if bad == 'too_few' else 2, bad=bad)
        b, (oid,) = fragment(db, cfg, '2', 1, bad=bad if bad == 'duplicate' else None)
        if bad == 'competing':
            fragment(db, cfg, '3', 2)
        db.commit()
        reconcile(db, [a, b] if bad == 'both' else [b], cfg)
        row = db.execute('SELECT * FROM body_members WHERE observation=?', (oid,)).fetchone()
        success = bad in (None, 'both')
        assert row['person'] == ('1' if success else '2')
        assert row['status'] == ('accepted' if success else 'provisional')
        if success:
            proof = json.loads(row['proof'])
            assert proof['reference_scope'] == 'scene' and proof['reason'] == 'mask_fragment_return'
            assert len(proof['mask_fragment']['witness_ids']) == 3
            assert proof['previous_attempts'][-1]['person'] == '2'
        if bad != 'both':
            assert db.execute('SELECT status FROM body_members WHERE observation=?', (ids[0],)).fetchone()[0] == 'provisional'
        assert db.execute('SELECT COUNT(*) FROM identity_merges').fetchone()[0] == 0


def contact(db, cfg, item, peer, *, bad=None):
    import numpy as np
    from stash_ai.recognition.contact_face_evidence import VERSION
    from tests.helpers.recognition import FACE
    scan = item['scan']
    oid, face = 'body-' + scan, 'face-' + scan
    fields = dict(pose_deviation=0., pixels=128, sharpness=150., query_only=bad == 'query')
    db.execute("INSERT INTO observations VALUES (?,?,?,0,'vtt',?,?,?,NULL,2,?,NULL)",
               (face, scan, int(bad == 'cue'), encoded(FACE.box), encoded(FACE.row), encoded(fields),
                np.array([0, 1] if bad == 'weak' else [1, 0], dtype='<f4').tobytes()))
    db.execute("INSERT INTO members VALUES (?,'known')", (face,))
    row, d = sample(0, person=None, name=oid)
    pose = json.loads(row['geometry'])
    pose['pose_refinement'].update(mask_score=.8, support_indices=[0, 1, 2, 6])
    claim = dict(observation=peer if bad != 'unknown' else 'missing', competing_head=False,
                 landmark_contact=bad == 'landmark', face_fraction=.11, pose_fraction=.15,
                 reason='peer_mask_contact')
    checks = dict.fromkeys(('head', 'shoulders', 'faces', 'face_landmark_mask'), 'confirmed')
    upper = dict(face_landmark_mask_support=1., peers=[claim], checks=checks)
    link = dict(face=face, version=VERSION, reason='peer_mask_contact',
                head_error=.07, head_points=[0, 1, 2], upper_body=upper)
    change(row, contact_face_evidence=link, mask_overlap_peak=0.)
    vector = np.zeros(4096, dtype='<f4')
    vector[1] = 1.
    db.execute("""INSERT INTO body_observations SELECT ?,scan,cue,seconds,contract,?,?,?,NULL,?,NULL
                  FROM body_observations WHERE id=?""",
               (oid, face, encoded(pose), row['quality'], vector.tobytes(), peer))
    d.update(status='withheld', reason='unconfirmed_contact_face')
    db.execute("INSERT INTO body_members VALUES (?,NULL,'auxiliary','withheld',?,?)",
               (oid, policy(cfg), encoded(d)))
    return oid


@pytest.mark.parametrize('bad', [None, 'frozen', 'query', 'unknown', 'cue', 'weak', 'landmark', 'stale'])
def test_contact_consensus_across_split_needs_independent_strict_faces_and_peer(tmp_path, bad):
    cfg = configured_cohort(tmp_path)
    with FaceDatabase(cfg.database) as state:
        db = state.connection
        db.execute("INSERT INTO people VALUES ('known','scope','ns',1,NULL,'token')")
        a, ids = fragment(db, cfg, '1', 2, bad=bad)
        b, (other,) = fragment(db, cfg, '2', 1)
        faces = [contact(db, cfg, a, ids[0]), contact(db, cfg, b, other, bad=bad)]
        db.commit()
        reconcile(db, [b] if bad == 'frozen' else [a, b], cfg)
        for oid in faces:
            member = db.execute('SELECT * FROM body_members WHERE observation=?', (oid,)).fetchone()
            proof = json.loads(member['proof'])
            if bad is None or bad == 'frozen' and oid == faces[1]:
                assert member['person'] == 'known' and member['status'] == 'accepted'
                assert proof['reference_scope'] == 'scene' and proof['reason'] == 'mask_face_consensus'
                assert proof['mask_faces']['witness_ids'] == sorted(faces)
                assert proof['previous_attempts'][-1]['reason'] == 'unconfirmed_contact_face'
            else:
                assert member['person'] is None and member['status'] == 'withheld'
        assert db.execute('SELECT COUNT(*) FROM identity_merges').fetchone()[0] == 0


@pytest.mark.parametrize('bad', [None, 'same', 'one_origin', 'delayed', 'unordered'])
def test_local_origins_only_allow_a_bounded_independent_bracket(bad):
    from stash_ai.recognition.foreground_fragments import supported_context
    a, q, b = [sample(i)[0] for i in range(3)]
    a.update(seconds=2., clock_origin=None if bad == 'one_origin' else 0.)
    q.update(scan='scene' if bad == 'same' else 'second', clock_origin=0., seconds=0.)
    b.update(scan=q['scan'], clock_origin=0., seconds=24. if bad == 'delayed' else 0. if bad == 'unordered' else 1.)
    assert supported_context([a], [b], [(q, [])]) is (bad is None)


@pytest.mark.parametrize('bad', [None, 'pending', 'no_anchor'])
def test_confirmed_attachment_must_be_rechecked_with_its_anchor(tmp_path, bad):
    cfg = configured_cohort(tmp_path)
    with FaceDatabase(cfg.database) as state:
        db = state.connection
        a, ids = fragment(db, cfg, '1', 2)
        b, queries = fragment(db, cfg, '2', 2)
        for i, oid in enumerate(ids):
            status = 'provisional' if i == 1 and bad == 'pending' else 'accepted'
            reason = 'body_confirmed_core_attachment' if i or bad == 'no_anchor' else 'body_scene_core'
            proof = encoded(dict(person='1', reason=reason, status=status))
            db.execute("UPDATE body_members SET status=?,role=?,proof=? WHERE observation=?",
                       (status, 'auxiliary' if i or bad == 'no_anchor' else 'anchor', proof, oid))
        db.commit()
        reconcile(db, [b], cfg)
        for oid in queries:
            assert db.execute('SELECT person FROM body_members WHERE observation=?', (oid,)).fetchone()[0] == (
                '2' if bad else '1')


@pytest.mark.parametrize('bad', [None, 'different', 'stale', 'missing', 'long'])
def test_clock_origin_is_independent_of_leading_silence(bad):
    from stash_ai.recognition.foreground_clock import separate, step
    first = dict(scan='a', seconds=53., clock_origin=51.)
    second = dict(scan='b', seconds=51., clock_origin=51.)
    if bad == 'different':
        second.update(clock_origin=48.)
    if bad == 'stale':
        second.update(seconds=48.)
    if bad == 'missing':
        first.pop('clock_origin')
    if bad == 'long':
        first.update(seconds=67.)
    assert bool(separate(first, second) and step(first, second, 3)) == (bad is None)


def test_repeated_origin_preserves_an_order_independent_camera_match(tmp_path):
    cfg = configured_cohort(tmp_path)
    with FaceDatabase(cfg.database) as state:
        db = state.connection
        a, _ = fragment(db, cfg, '1', 2)
        b, (oid,) = fragment(db, cfg, '2', 1)
        db.execute("UPDATE scans SET manifest=?", (encoded(dict(cues=[[51.]])),))
        db.commit()
        reconcile(db, [a, b], cfg)
        assert db.execute('SELECT status FROM body_members WHERE observation=?', (oid,)).fetchone()[0] == 'accepted'

import json

import pytest

from stash_ai.recognition.contact_face_evidence import VERSION
from stash_ai.recognition.database import FaceDatabase
from stash_ai.recognition.foreground_scenes import reconcile
from tests.test_foreground_fragments import fragment
from tests.test_foreground_identity import change, crossing, paired_turn, sample, trial
from tests.test_foreground_scenes import configured_cohort


@pytest.mark.parametrize('bad', [None, 'head', 'motion', 'duplicate', 'weak'])
def test_truncated_crossing_can_veto_but_cannot_assign(bad):
    items, record = crossing()
    items.pop(0)
    for r, d in items:
        r['cue'] -= 1
    record['face_regions'] = {k - 1: v for k, v in record['face_regions'].items() if k}
    if bad == 'head':
        record['face_regions'].pop(1)
    if bad == 'motion':
        change(items[1][0], transition_verified=False)
    if bad == 'duplicate':
        change(items[1][0], pixel_digest='r3')
    if bad == 'weak':
        items[0][0]['scores']['r2'] = .3
    d = trial(items, record=record)
    assert (d['r3']['reason'] == 'mask_disputed_endpoint') == (bad is None)
    if not bad:
        assert d['r3']['person'] is None and d['control']['person'] == 'pair'
        assert all(v['status'] != 'accepted' for v in d.values())


@pytest.mark.parametrize('bad', [None, 'body', 'face', 'owner', 'crowd', 'support'])
def test_truncated_turn_requires_an_independent_third_subject(bad):
    items = paired_turn()[1:]
    for r, _ in items:
        r['cue'] -= 1
        change(r, frame_signature='30' * 48)
    for i in [0, 2]:
        r, d = sample(i, name=f'extra{i}', person='third', score=.05)
        r.update(face_person='other' if i and bad == 'owner' else 'third', face=f'f{i}',
                 _face_vector=.32 if bad == 'face' else .75)
        d.update(status='accepted', person=r['face_person'], reason='measured_face_association')
        g = json.loads(r['geometry'])
        g['pose_refinement']['mask_pixels'] = 10000 if bad != 'crowd' else 50000
        r['geometry'] = json.dumps(g)
        change(r, contact_face_evidence=dict(version=VERSION, confirmed=True, face=r['face']))
        if not i:
            r['scores'] = dict(extra2=.2 if bad == 'body' else .7)
        items.append((r, d))
    result = trial(items, min_support=4 if bad == 'support' else 2)
    assert (result['r1']['reason'] == 'mask_pair_turn') == (bad is None)


@pytest.mark.parametrize('bad', [None, 'alias', 'root', 'partial'])
def test_frozen_track_can_receive_a_complete_anonymous_core_only(tmp_path, bad):
    cfg = configured_cohort(tmp_path)
    with FaceDatabase(cfg.database) as state:
        db = state.connection
        old, ids = fragment(db, cfg, '1', 2)
        new, current = fragment(db, cfg, '2', 2)
        db.execute("""UPDATE body_members SET status='accepted',
                    proof=json_set(proof, '$.reason', ?, '$.status', 'accepted') WHERE person='2'""",
                   ('measured_face_association' if bad == 'root' else 'body_scene_core',))
        if bad == 'partial':
            db.execute("UPDATE body_members SET proof=json_set(proof,'$.contested_by','third') "
                       "WHERE observation=?", (current[-1],))
        if bad == 'alias':
            db.execute("INSERT INTO identity_merges VALUES ('2','1',0,'{}','local')")
        db.commit()
        before = list(map(tuple, db.execute("SELECT * FROM body_members WHERE person='1' ORDER BY observation")))
        reconcile(db, [new], cfg)
        for oid in current:
            d = db.execute("SELECT * FROM body_members WHERE observation=?", (oid,)).fetchone()
            assert d['person'] == ('2' if bad else '1')
        after = list(map(tuple, db.execute("SELECT * FROM body_members WHERE observation IN (?,?) ORDER BY observation", ids)))
        assert before == after

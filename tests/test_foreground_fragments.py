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
                                 'too_few', 'disabled', 'budget', 'both', 'camera', 'size', 'missing'])
def test_attachment_needs_unique_independent_views_without_aliasing(tmp_path, bad):
    cfg = configured_cohort(tmp_path)
    if bad == 'budget':
        cfg.data['sapiensid']['execution']['reference_bytes'] = 1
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

import json
import zlib

import numpy as np
import pytest

from stash_ai.recognition.database import FaceDatabase
from stash_ai.recognition.foreground_scenes import reconcile
from tests.test_foreground_fragments import configured_cohort, fragment
from tests.test_foreground_scenes import owners


def measured(db, cfg, key, *, bad=None):
    item, ids = fragment(db, cfg, key, 2, bad=bad)
    for i, oid in enumerate(ids):
        mask = np.zeros((120, 80), dtype=bool)
        x = 40 if bad == 'disjoint' else i + 1
        mask[:, x:x+36] = True
        value = json.loads(db.execute('SELECT geometry FROM body_observations WHERE id=?', (oid,)).fetchone()[0])
        bounds = [80, 80, 160, 200]
        value.update(bounds=bounds)
        value['pose_refinement'].update(bounds=bounds, mask_pixels=int(mask.sum()),
                                        support_indices=[0, 1, 2, 5, 6, 11, 12])
        db.execute('UPDATE body_observations SET geometry=? WHERE id=?', (json.dumps(value), oid))
        payload = zlib.compress(np.packbits(mask).tobytes())
        if bad != 'missing_mask':
            db.execute('INSERT INTO body_quality_masks VALUES (?,?)',
                       (oid, b'broken' if bad == 'corrupt' else payload))
        db.execute("""UPDATE body_members SET status='accepted',
                   proof=json_set(proof,'$.reason','mask_group_confirmed','$.status','accepted')
                   WHERE observation=?""", (oid,))
    return item, ids


@pytest.mark.parametrize('bad', [None, 'frozen', 'disjoint', 'corrupt', 'missing_mask', 'camera',
                                 'duplicate', 'occupied', 'contaminated', 'alias', 'third'])
def test_equal_boxes_require_independent_actual_silhouettes(tmp_path, bad):
    cfg = configured_cohort(tmp_path)
    with FaceDatabase(cfg.database) as state:
        db = state.connection
        a, left = measured(db, cfg, '1', bad=bad if bad == 'duplicate' else None)
        b, right = measured(db, cfg, '2', bad=bad)
        selected = [b] if bad == 'frozen' else [a, b]
        if bad == 'third':
            selected.append(measured(db, cfg, '3')[0])
        if bad == 'alias':
            db.execute("UPDATE people SET performer='7' WHERE id IN ('1','2')")
        db.commit()
        reconcile(db, selected, cfg)
        assert (owners(db, left) == owners(db, right)) == (bad in (None, 'frozen'))
        if bad == 'frozen':
            assert owners(db, left) == ['1', '1']
        assert not db.execute('SELECT 1 FROM identity_merges').fetchone()


@pytest.mark.parametrize('bad', [None, 'selected', 'alias', 'disjoint', 'corrupt', 'budget', 'accepted'])
def test_frozen_queries_need_an_accepted_target_and_replay_permission(tmp_path, bad):
    from stash_ai.recognition.foreground_replay import expand
    cfg = configured_cohort(tmp_path)
    cfg.data['sapiensid']['consolidation']['scope'] = 'selected' if bad == 'selected' else 'retained'
    if bad == 'budget':
        cfg.data['sapiensid']['execution']['reference_bytes'] = 1
    with FaceDatabase(cfg.database) as state:
        db = state.connection
        a, left = measured(db, cfg, '1')
        b, right = measured(db, cfg, '2', bad=bad)
        if bad != 'accepted':
            db.execute("""UPDATE body_members SET status='provisional',
                       proof=json_set(proof,'$.reason','contact_birth_pending','$.status','provisional')
                       WHERE person='2'""")
        if bad == 'alias':
            db.execute("UPDATE people SET performer='7' WHERE id='2'")
        db.commit()
        before = db.total_changes
        assert expand(db, [a], cfg) == ([a] if bad else [a, b])
        assert db.total_changes == before
        assert owners(db, right) == ['2', '2']
        if not bad:
            reconcile(db, [a, b], cfg)
            assert owners(db, left) == owners(db, right) == ['1', '1']


@pytest.mark.parametrize('reverse',[False,True])
def test_older_explicit_scans_survive_overlapping_recent_window(tmp_path,reverse):
    from stash_ai.recognition.foreground_scenes import candidates
    from tests.test_recognition_body_global import scene
    cfg = configured_cohort(tmp_path)
    with FaceDatabase(cfg.database) as state:
        db = state.connection
        a, left = measured(db,cfg,'1')
        b, right = measured(db,cfg,'2')
        others = [scene(db,cfg,str(i),vectors=[[0,1]])[0] for i in range(3,53)]
        selected = [a,b,*others]
        if reverse:
            selected.reverse()
        db.commit()
        assert {r['id'] for r in candidates(db,selected,12)} == {s['scan'] for s in selected}
        reconcile(db,selected,cfg)
        assert owners(db,left)==owners(db,right)


def test_no_truncated_explicit_prefix_or_unbounded_search(tmp_path):
    from stash_ai.recognition.foreground_scenes import candidates
    from tests.test_recognition_body_global import scene
    cfg = configured_cohort(tmp_path)
    with FaceDatabase(cfg.database) as state:
        db = state.connection
        selected = [scene(db,cfg,str(i),vectors=[[0,1]])[0] for i in range(1,66)]
        for order in [selected,selected[::-1]]:
            chosen = candidates(db,order,12)
            assert {r['id'] for r in chosen} == {s['scan'] for s in selected[-32:]}

"""A better anonymous body bank must not displace a verified existing label."""
import json
import pytest

from stash_ai.recognition.assignment_explanation import body
from stash_ai.recognition.body_identity import policy
from stash_ai.recognition.database import FaceDatabase
from stash_ai.recognition.foreground_lineage import capture
from stash_ai.recognition.foreground_scenes import reconcile
from tests.test_stable_mask_returns import configured_cohort, measured, owners


@pytest.mark.parametrize('bad', [None, 'repeat', 'published', 'partial', 'stale',
                                 'other_bank', 'tentative', 'disjoint', 'budget', 'selected'])
def test_proven_stationary_return_keeps_original_label_and_new_anchors(tmp_path, bad):
    cfg = configured_cohort(tmp_path)
    cfg.data['sapiensid']['consolidation']['scope'] = 'selected' if bad == 'selected' else 'retained'
    with FaceDatabase(cfg.database) as state:
        db = state.connection
        a, left = measured(db, cfg, '1')
        b, right = measured(db, cfg, '2', bad=bad)
        selected = [a, b]
        db.execute("""UPDATE body_members SET role='anchor',
                   proof=json_set(proof,'$.role','anchor','$.reason','body_scene_core') WHERE person='2'""")
        if bad != 'other_bank':
            db.execute("UPDATE body_members SET person=NULL,status='withheld' WHERE person='2'")
        if bad == 'repeat':
            db.execute("UPDATE body_members SET person='1',status='accepted' WHERE person IS NULL")
        if bad == 'published':
            db.execute("UPDATE people SET performer='99' WHERE id='2'")
        if bad == 'partial':
            db.execute("UPDATE body_members SET person=NULL WHERE observation=?", (left[0],))
        if bad == 'stale':
            db.execute("UPDATE body_members SET policy='old' WHERE person='1'")
        if bad == 'tentative':
            db.execute("UPDATE body_members SET status='provisional' WHERE person='1'")
        if bad == 'budget':
            cfg.data['sapiensid']['execution']['reference_bytes'] = 1
        db.commit()
        changes = db.total_changes
        history = capture(db, selected, cfg)
        assert db.total_changes == changes
        if bad == 'budget':
            cfg.data['sapiensid']['execution']['reference_bytes'] = 2**26
        for key, ids in [('1', left), ('2', right)]:
            db.executemany("UPDATE body_members SET person=?,status='accepted',policy=? WHERE observation=?",
                           [(key, policy(cfg), oid) for oid in ids])
        db.commit()
        reconcile(db, selected, cfg, history=history)
        keep = bad in (None, 'repeat')
        assert owners(db, right) == (['1', '1'] if keep else ['2', '2'])
        assert owners(db, left) == (['1', '1'] if keep or bad == 'disjoint' else ['2', '2'])
        assert not db.execute("SELECT 1 FROM identity_merges").fetchone()
        for oid in right + left:
            row = db.execute("SELECT * FROM body_members WHERE observation=?", (oid,)).fetchone()
            proof = json.loads(row['proof'])
            assert row['role'] == ('anchor' if oid in right else 'auxiliary')
            if keep:
                assert proof['person'] == '1' and proof['retained_body_label']
                if oid in right:
                    assert proof['reason'] == 'body_scene_core'
                else:
                    assert proof['reason'] == 'mask_stationary_return' and proof['mask_fragment']['mask_iou'] >= .7

                item = body(proof, linked_face=None, role=row['role'], status=row['status'],
                            policy=row['policy'], current=True, merges={}, target='1')
                assert item['decisions'][0]['metrics']['retained_body_label'] is True

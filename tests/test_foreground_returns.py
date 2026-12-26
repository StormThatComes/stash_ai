import json
import math

import pytest

from stash_ai.recognition.body_global import report, reconcile
from stash_ai.recognition.body_identity import rebuild
from stash_ai.recognition.database import FaceDatabase
from stash_ai.recognition.foreground_returns import blocker
from tests.test_recognition_body_global import configured, scene


@pytest.mark.parametrize('bad', [None, 'weak', 'floor', 'same', 'one', 'face', 'mean', 'small'])
def test_foreground_query_demands_complete_support_from_a_different_scan(tmp_path, bad):
    cfg = configured(tmp_path)
    cfg.data['sapiensid']['identities'].update(match_threshold=.36, cohesion_threshold=.315,
                                             ambiguity_margin=.01, contact_birth_support=2)
    cfg.data['sapiensid']['matching'].update(face_floor=.3)
    a = dict(foreground_query=True, cues={('a', 1)}, support=1 if bad in ('one', 'small') else 2)
    b = dict(cues={('a' if bad == 'same' else 'b', 0)}, support=1 if bad == 'one' else 2)
    mean = .42 if bad == 'mean' else .67
    minimum = .34 if bad == 'floor' else .41 if bad == 'small' else .55
    face = .31 if bad == 'face' else None
    if bad == 'weak':
        minimum = .2
    assert bool(blocker(a, b, cfg, mean, minimum, face)) == bool(bad)
    if bad != 'same':
        assert blocker(a, b, cfg, .62, .51, .55) is None


@pytest.mark.parametrize('similarity,merged', [(.6, True), (.415, False)])
def test_global_queries_retain_an_established_target_and_never_become_anchors(tmp_path, similarity, merged):
    cfg = configured(tmp_path)
    cfg.data['sapiensid']['identities'].update(min_support=2, attach_min_support=1, match_threshold=.36,
                                             cohesion_threshold=.315, ambiguity_margin=.01)
    cfg.data['sapiensid']['global_matching'].update(enabled=False, min_support=2, match_threshold=.14,
                                                  cohesion_threshold=.03)
    with FaceDatabase(cfg.database) as state:
        db = state.connection
        a, ids = scene(db, cfg, '1', vectors=[[1, 0]]*2)
        b, anchors = scene(db, cfg, '2', vectors=[[similarity, math.sqrt(1 - similarity**2)]]*2)
        selected = [a, b]
        db.commit()
        cfg.data['sapiensid']['global_matching']['enabled'] = True
        rebuild(state, [a], cfg, {a['scan']: []})
        rebuild(state, [b], cfg, {b['scan']: []})
        target = db.execute('SELECT person FROM body_members WHERE observation=?', (anchors[0],)).fetchone()[0]
        for oid in ids:
            db.execute("UPDATE body_members SET status='provisional',role='auxiliary',"
                       "proof=json_set(proof,'$.foreground_query',1,'$.status','provisional',"
                       "'$.reason','contact_birth_pending','$.role','auxiliary') WHERE observation=?", (oid,))
        db.commit()
        plan = report(db, cfg, 'scope', 'ns')
        assert any(p['outcome'] == 'merge' for p in plan['decisions']) == merged
        reconcile(state, selected, cfg)
        for oid in ids:
            m = db.execute('SELECT * FROM body_members WHERE observation=?', (oid,)).fetchone()
            proof = json.loads(m['proof'])
            assert m['role'] == 'auxiliary' and (m['person'] == target) == merged
            if merged:
                assert m['status'] == 'accepted' and proof['reason'] == 'mask_global_confirmation'
                assert proof['previous_attempts'][-1]['reason'] == 'contact_birth_pending'
            else:
                assert m['status'] == 'provisional'
        assert db.execute("SELECT COUNT(*) FROM body_members WHERE role='anchor'").fetchone()[0] == 2

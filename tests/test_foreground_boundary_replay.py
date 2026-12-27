"""Replaying an anonymous crossing must not regroup the independent faces."""
import pytest

from stash_ai.recognition import foreground_replay, hybrid_merge
from stash_ai.recognition.database import FaceDatabase, encoded
from stash_ai.recognition.rebuild import rebuild_selected
from tests.test_foreground_fragments import configured_cohort, fragment


@pytest.mark.parametrize('bad', [None, 'selected', 'limit', 'competing', 'accepted', 'stale', 'alias'])
def test_boundary_requests_only_the_missing_body_evidence(tmp_path, bad):
    cfg = configured_cohort(tmp_path)
    cfg.data['sapiensid']['consolidation'].update(scope='selected' if bad == 'selected' else 'retained')
    if bad == 'limit':
        cfg.data['sapiensid']['consolidation']['max_scenes'] = 1
    with FaceDatabase(cfg.database) as state:
        db = state.connection
        a, old = fragment(db, cfg, '1', 2)
        b, current = fragment(db, cfg, '2', 2)
        for i, oid in enumerate(current):
            reason = 'mask_fragment_return' if bad == 'competing' and i else 'mask_boundary_path'
            p = dict(reason=reason, reference_scope='scene', mask_fragment=dict(witness_ids=[*old, oid]))
            db.execute("UPDATE body_members SET status='accepted',role='auxiliary',proof=? WHERE observation=?",
                       (encoded(p), oid))
        if bad == 'accepted':
            db.executemany("UPDATE body_members SET status='accepted' WHERE observation=?", [(v,) for v in old])
        if bad == 'stale':
            db.executemany("UPDATE body_members SET policy='obsolete' WHERE observation=?", [(v,) for v in old])
        if bad == 'alias':
            db.execute("INSERT INTO scans SELECT 'later',scope,scene,namespace,'later',policy_sha,"
                       "manifest,coverage,total,0,'partial' FROM scans WHERE id=?", (a['scan'],))
        db.commit()
        before = db.total_changes
        items = foreground_replay.expand(db, [b], cfg)
        assert db.total_changes == before
        if bad is None:
            assert items == [a, b] and getattr(items, 'faces', items) == [b]
            assert items.boundary == [a]
        else:
            assert items == ([a, b] if bad == 'competing' else [b])
            assert not getattr(items, 'boundary', [])


@pytest.mark.parametrize('ordinary,collect', [(False, False), (False, True), (True, True)])
def test_body_rebuild_leaves_faces_in_their_original_partition(tmp_path, monkeypatch, ordinary, collect):
    from stash_ai.recognition import body_identity
    cfg = configured_cohort(tmp_path)
    cfg.data['sapiensid']['consolidation'].update(scope='retained')
    with FaceDatabase(cfg.database) as state:
        db = state.connection
        state.collect_publication_results = collect
        a, _ = fragment(db, cfg, '1', 2)
        b, _ = fragment(db, cfg, '2', 2)
        c, _ = fragment(db, cfg, '3', 2)
        db.commit()
        faces, bodies = [], []
        face_rebuild, body_rebuild = hybrid_merge.rebuild, body_identity.rebuild
        def trace_faces(database, selected, *args):
            faces.append(selected)
            return face_rebuild(database, selected, *args)
        def trace_bodies(database, selected, *args):
            bodies.append(selected)
            return body_rebuild(database, selected, *args)
        full = [a, b, c] if ordinary else [a, b]
        def nominate(*args):
            return foreground_replay.BoundarySelection(full, {a['scan']})
        monkeypatch.setattr(foreground_replay, 'expand', nominate)
        monkeypatch.setattr(hybrid_merge, 'rebuild', trace_faces)
        monkeypatch.setattr(body_identity, 'rebuild', trace_bodies)
        result = rebuild_selected(state, [b], cfg)
        assert faces == ([[b], [b, c]] if ordinary else [[b]])
        assert bodies[-1] == full == state.last_rebuild_selection
        if collect:
            assert set(result) == {s['scan'] for s in full}
        else:
            assert not result
        assert not db.execute("SELECT 1 FROM publications").fetchone()


@pytest.mark.parametrize('covered', [False, True])
def test_no_replay_above_budget_or_when_already_processed(tmp_path, covered):
    from stash_ai.recognition.rebuild import _replay_boundary
    cfg = configured_cohort(tmp_path)
    cfg.data['sapiensid']['consolidation']['max_scenes'] = 2
    selected = [dict(scan='a', scene='1'), dict(scan='b', scene='2')]
    extra = selected[:1] if covered else [dict(scan='c', scene='3')]
    result = object()
    assert _replay_boundary(None, selected, extra, cfg, None, result, True) is result

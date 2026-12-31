"""A body consolidation changes the hybrid stamp once, not the next rebuild's inputs."""
import pytest
from stash_ai.recognition import body_cache, hybrid_merge
from stash_ai.recognition.database import FaceDatabase
from stash_ai.recognition.rebuild import rebuild_selected
from stash_ai.recognition.replay_intervention import trial
from tests.test_recognition_body_global import configured, scene


def setup_scenes(state, config):
    db = state.connection
    selected = [scene(db, config, label)[0] for label in ('1', '2')]
    db.commit()
    rebuild_selected(state, selected, config)
    return selected


def snapshot(db):
    return [tuple(row) for row in db.execute(
        'SELECT observation, person, status, role, proof FROM body_members ORDER BY observation')]


def test_final_global_ownership_is_reused_on_the_next_run(tmp_path, monkeypatch):
    cfg = configured(tmp_path)
    with FaceDatabase(cfg.database) as state:
        db = state.connection
        selected = setup_scenes(state, cfg)
        original = snapshot(db)
        assert len(original) == 6 and len({row[1] for row in original}) == 1
        key, current = hybrid_merge.signature(db, selected, cfg)
        # A check of only the earlier face stamp would replay the merged
        # memberships as new history and potentially change the partition.
        previous = db.execute('SELECT value FROM metadata WHERE key=?', ('hybrid-rebuild:'+key,)).fetchone()
        assert previous[0] != current
        assert body_cache.cached(db, selected, cfg)
        monkeypatch.setattr(hybrid_merge, 'apply', lambda *a, **k: pytest.fail('repeated hybrid decision'))
        for _ in range(2):
            rebuild_selected(state, selected, cfg)
            assert state.face_rebuild_mode == state.hybrid_rebuild_mode == state.body_rebuild_mode == 'warm'
            assert snapshot(db) == original


@pytest.mark.parametrize('change', ['evidence','policy','selection','signature','pending','controlled'])
def test_settled_state_never_authorizes_changed_inputs(tmp_path, monkeypatch, change):
    cfg = configured(tmp_path)
    with FaceDatabase(cfg.database) as state:
        db = state.connection
        selected = setup_scenes(state, cfg)
        key, signature = hybrid_merge.signature(db, selected, cfg)
        def matches():
            marker = hybrid_merge._settled(db, selected, cfg, key, signature)
            return marker and db.execute('SELECT 1 FROM metadata WHERE key=? AND value=?', marker).fetchone()
        assert matches()
        if change == 'evidence':
            with db:
                db.execute("UPDATE body_members SET proof='{}'")
        elif change == 'policy':
            monkeypatch.setattr(body_cache, 'GLOBAL_POLICY_VERSION', 'updated')
        elif change == 'selection':
            selected = selected[:1]
        elif change == 'signature':
            signature = 'changed'
        elif change == 'pending':
            from stash_ai.recognition import staged_aliases
            monkeypatch.setattr(staged_aliases, 'waiting', lambda *args: True)
        else:
            with trial(None, {}):
                assert not matches()
            return
        assert not matches()


def test_interrupted_finalization_cannot_publish_settled_result(tmp_path, monkeypatch):
    cfg = configured(tmp_path)
    with FaceDatabase(cfg.database) as state:
        original = hybrid_merge.remember_settled
        def fail(*args):
            original(*args)
            raise RuntimeError('interrupted')
        monkeypatch.setattr(hybrid_merge, 'remember_settled', fail)
        with pytest.raises(RuntimeError, match='interrupted'):
            setup_scenes(state, cfg)
        assert not snapshot(state.connection)
        assert not state.connection.execute("SELECT 1 FROM metadata WHERE key LIKE 'hybrid-settled:%'").fetchone()

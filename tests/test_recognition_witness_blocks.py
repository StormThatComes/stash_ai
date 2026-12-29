from contextlib import nullcontext
import pickle

import numpy as np
import pytest

from stash_ai.recognition import derived_cache, run_cache
from stash_ai.recognition.database import FaceDatabase
from stash_ai.recognition.disk_body_modes import Matrix
from stash_ai.recognition.hybrid_evidence import scores
from stash_ai.recognition.hybrid_references import catalogue_rows
from stash_ai.recognition.models import namespace
from tests.test_recognition_hybrid_merge import prepared


def test_block_cache_charges_vectors_and_weights_and_respects_generation(tmp_path, monkeypatch):
    cfg, _ = prepared(tmp_path)
    data, weights = tmp_path / 'bank', tmp_path / 'weights'
    a = np.eye(3, 4096, dtype='<f4')
    data.write_bytes(a.tobytes())
    weights.write_bytes(bytes([1, 0, 1]))
    bank = Matrix(data, 3, weights_path=weights)
    expected = scores(a[:1], bank)
    with run_cache.scope(cfg) as cache:
        assert scores(a[:1], bank) == expected
        assert cache.matrix_bytes >= a.nbytes + 3 * 8
        with monkeypatch.context() as patch:
            patch.setattr(np, 'fromfile', lambda *args, **kw: pytest.fail('repeated disk read'))
            assert scores(a[:1], bank) == expected
            assert not bank[:].flags.writeable
        other = pickle.loads(pickle.dumps(bank))
        data.write_bytes(b'')
        with pytest.raises(ValueError, match='Incomplete'):
            other[:]
        cache.retain_numeric()
        assert cache.matrix_bytes == 0
        with pytest.raises(ValueError, match='Incomplete'):
            bank[:]


def test_fingerprint_streams_into_spool_once_and_replays_unchanged(tmp_path):
    cfg, people = prepared(tmp_path)
    with FaceDatabase(cfg.database) as store, derived_cache.scope(store, cfg):
        calls = []
        store.connection.set_trace_callback(calls.append)
        def read():
            rows = catalogue_rows(store.connection, cfg, 'scope', namespace(cfg), people[:1])[people[0]]
            return [r['id'] for r in rows], rows.witnesses, rows.support
        cold = read()
        assert len(cold[0]) == 3
        assert sum("AS evidence_kind,m.person AS owner" in s for s in calls) == 1
        assert read() == cold
        store.connection.execute("UPDATE observations SET rejected='rejected' WHERE id=?", (cold[0][0],))
        assert read()[0] == cold[0][1:]


def test_hybrid_modes_recheck_model_collection_and_face_policy(tmp_path):
    config, people = prepared(tmp_path)
    owner = people[0]
    with FaceDatabase(config.database) as state:
        def read(cached):
            with derived_cache.scope(state, config) if cached else nullcontext():
                rows = catalogue_rows(state.connection, config, 'scope', namespace(config), [owner])[owner]
                return len(rows), rows.support, len(rows.witnesses), sum(map(len, rows.modes))

        expected = read(False)
        assert expected == (3, 3, 3, 3)
        assert read(True) == expected
        for group, key, value in (
            (config.data['sapiensid']['pose'], 'keypoint_score_threshold', .69),
            (config.data['sapiensid']['collection'], 'min_sharpness', 200),
            (config.data['detection'], 'min_face_pixels', 500),
        ):
            previous, group[key] = group[key], value
            assert read(False) == (0, 0, 0, 0)
            assert read(True) == read(False)
            group[key] = previous
            assert read(True) == expected


def test_no_eligible_body_avoids_spooling_and_rechecks_after_write(tmp_path, monkeypatch):
    from stash_ai.recognition import disk_body_modes

    config, people = prepared(tmp_path)
    owner = people[0]
    with FaceDatabase(config.database) as state, derived_cache.scope(state, config):
        db = state.connection
        db.execute("UPDATE person_evidence SET metadata=json_set(metadata,'$.quality.keypoints',0)")
        def read():
            return catalogue_rows(db, config, 'scope', namespace(config), [owner])[owner]

        with monkeypatch.context() as patch:
            patch.setattr(disk_body_modes, 'Records', lambda: pytest.fail('empty appearance bank opened a disk spool'))
            assert read().support == read().support == 0
        db.execute("UPDATE person_evidence SET metadata=json_set(metadata,'$.quality.keypoints',17)")
        assert read().support == 3

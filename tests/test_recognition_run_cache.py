"""Run cache transparency across content, ownership and transaction changes."""
import json
import sqlite3
import numpy as np
import pytest

from stash_ai.recognition import run_cache, scoring
from stash_ai.recognition.clustering import Group, vector
from stash_ai.recognition.database import FaceDatabase
from tests.test_recognition_clustering import setup
from tests.test_recognition_identity_merges import changed
from tests.test_recognition_score_blocks import groups, immutable


def test_pose_cache_retains_raw_measurement_and_never_ownership(tmp_path,monkeypatch):
    from stash_ai.recognition import view_prototypes as views
    calls=[]
    raw=json.dumps([0,0,100,100,20,20,80,20,65,50,24,76,76,76,.99])
    real=views._measure_pose
    def measure(geometry):
        calls.append(geometry)
        return real(geometry)
    monkeypatch.setattr(views,'_measure_pose',measure)
    with run_cache.scope(setup(tmp_path)) as cache:
        assert views.pose_view(raw)=='right'
        assert views.pose_view(raw,neutral=.3)=='neutral'
        assert views.pose_view('[]')==views.pose_view('[]')=='unknown'
        assert calls==[raw,'[]']
        mutable=json.loads(raw)
        assert views.pose_view(mutable)=='right'
        mutable[8]=35
        assert views.pose_view(mutable)=='left'
        assert cache.size<=cache.limit
    assert views.pose_view(raw)=='right'
    assert len(calls)==5


def test_vectors_validate_once_per_content_not_observation_label(tmp_path, monkeypatch):
    config = setup(tmp_path)
    row = dict(id='same', dimensions=4, embedding=immutable([1,0,0,0]).base)
    with run_cache.scope(config) as cache:
        first = vector(row)
        assert not first.flags.writeable
        monkeypatch.setattr(np.linalg, 'norm', lambda a: pytest.fail('revalidated cached content'))
        assert vector(dict(row, id='other')) is first
        assert cache.size <= cache.limit
    monkeypatch.undo()
    with run_cache.scope(config):
        assert not np.array_equal(vector(row), vector(dict(row, embedding=immutable([0,1,0,0]).base)))
        with pytest.raises(ValueError):
            vector(dict(row, embedding=immutable([2,0,0,0]).base))
        with pytest.raises(ValueError):
            vector(dict(row, dimensions=True))


def test_metadata_is_deeply_immutable_and_visibility_preserved(tmp_path):
    from stash_ai.recognition.visibility import CONTRACT_ID, cached
    raw = json.dumps(dict(visible_face_fraction=.9, visibility=dict(contract=CONTRACT_ID), box=[1,2]))
    with run_cache.scope(setup(tmp_path)):
        result = run_cache.metadata(raw)
        assert run_cache.metadata(raw) is result
        assert cached(result)
        with pytest.raises(TypeError):
            result['visibility']['contract'] = 'bad'
        with pytest.raises(TypeError):
            result['box'][0] = 0


def test_packed_banks_reuse_equal_content_and_invalidate_new_content(tmp_path, monkeypatch):
    references, query = groups(128)
    with run_cache.scope(setup(tmp_path)):
        first = scoring._prepared(references, query)
        rebuilt = [Group('new'+g.identifier, tuple(immutable(v.copy()) for v in g.samples), True) for g in references]
        assert scoring._prepared(rebuilt, query) is not None
        assert scoring._prepared(rebuilt, query)[0] is first[0]
        assert not first[0].flags.writeable
        rebuilt[0].samples = (immutable(-query),) + rebuilt[0].samples[1:]
        assert scoring._prepared(rebuilt, query)[0] is not first[0]
        rebuilt[0].samples = tuple(v.copy() for v in rebuilt[0].samples)
        assert scoring._prepared(rebuilt, query)[0] is not scoring._prepared(rebuilt, query)[0]


def test_joint_budget_matrix_subcap_and_zero_cache(tmp_path):
    cache = run_cache.Cache(2000, 800)
    cache.put(('matrix', 1), 1, 200)
    cache.put(('matrix', 2), 2, 200)
    assert cache.get(('matrix', 1)) is run_cache.MISSING
    cache.put(('vector', 1), 1, 800)
    assert cache.size <= cache.limit and cache.peak <= cache.limit
    with run_cache.scope(changed(setup(tmp_path), execution={'rebuild_cache_bytes': 0})) as cache:
        assert run_cache.metadata('{"a":1}')['a'] == 1
        assert not cache.entries
    assert run_cache.current() is None


def test_copresence_cache_handles_updates_external_writes_and_rollback(tmp_path, monkeypatch):
    from stash_ai.recognition import global_views
    from tests.test_recognition_global_views import config_for, seed, A, X
    config = config_for(tmp_path)
    with FaceDatabase(config.database) as state:
        db = state.connection
        first, left = seed(state, config, '1', A)
        second, right = seed(state, config, '2', X)
        db.commit()
        observation = db.execute('SELECT id FROM observations WHERE scan=? LIMIT 1', (second,)).fetchone()[0]
        original, calls = global_views._cooccurs_sql, []
        def counted(*args):
            calls.append(1)
            return original(*args)
        monkeypatch.setattr(global_views, '_cooccurs_sql', counted)
        with run_cache.scope(config):
            assert not global_views._cooccurs(db, left, right)
            assert not global_views._cooccurs(db, left, right)
            assert len(calls) == 1
            db.execute('UPDATE observations SET scan=?,cue=0 WHERE id=?', (first, observation))
            assert global_views._cooccurs(db, left, right)
            db.rollback()
            assert not global_views._cooccurs(db, left, right)
            with sqlite3.connect(config.database) as external:
                external.execute('UPDATE observations SET scan=?,cue=0 WHERE id=?', (first, observation))
            assert global_views._cooccurs(db, left, right)


def test_pair_cache_keeps_original_reduction_and_bypasses_mutable_inputs(tmp_path):
    left, right = [immutable([1,0]), immutable([0,1])], [immutable([.6,.8])]
    with run_cache.scope(setup(tmp_path)) as cache:
        expected = run_cache.cross_scores(left, right)
        assert run_cache.cross_scores([immutable(a.copy()) for a in left], right) == expected
        assert any(k[0] == 'pair' for k in cache.entries)
        right = [right[0].copy()]
        right[0][:] = -right[0]
        assert run_cache.cross_scores(left, right)[0] < 0


def test_matrix_accounting_survives_replacement_touch_discard_and_global_eviction():
    cache = run_cache.Cache(4000, 1600)
    def check():
        actual = {k: v[1] for k, v in cache.entries.items() if k[0] == 'matrix'}
        assert cache.matrix_bytes == sum(actual.values())
        assert set(cache.matrices) == set(actual)
        assert cache.size == sum(v[1] for v in cache.entries.values())
    cache.put(('matrix', 1), 1, 200)
    cache.put(('matrix', 2), 2, 200)
    cache.get(('matrix', 1))
    cache.put(('matrix', 3), 3, 200)
    assert cache.get(('matrix', 2)) is run_cache.MISSING
    check()
    cache.put(('matrix', 1), 4, 100)
    check()
    cache.discard(lambda key: key == ('matrix', 3))
    check()
    cache.put(('vector', 1), 5, 3300)
    check()
    assert not cache.matrices
    cache.clear()
    check()


def test_hybrid_packed_content_is_shared_and_mutation_invalidates(tmp_path):
    a=np.eye(4,dtype='float32')
    with run_cache.scope(setup(tmp_path)):
        first=run_cache.packed(a)
        assert run_cache.packed(a.copy()) is first
        assert not first.flags.writeable
        a[0,0]=-1
        assert run_cache.packed(a) is not first
        assert first[0,0]==1


def test_committed_cache_metadata_does_not_invalidate_evidence(tmp_path):
    config=setup(tmp_path)
    with FaceDatabase(config.database) as state,run_cache.scope(config):
        db=state.connection
        db.commit()
        first=run_cache.database_key(db)
        db.execute("INSERT INTO metadata VALUES ('disposable-cache','value')")
        assert run_cache.database_key(db)!=first
        db.commit()
        assert run_cache.database_key(db)==first


def test_cache_pressure_reasons_and_denied_matrix_reservation(monkeypatch):
    from collections import Counter
    from types import SimpleNamespace
    counts = Counter()
    monkeypatch.setattr(run_cache, 'count', lambda k: counts.update([k]))
    cache = run_cache.Cache(1600, 800)
    cache.get(('matrix', 0))
    cache.put(('matrix', 1), 1, 150)
    cache.get(('matrix', 2))
    cache.put(('matrix', 2), 2, 150)
    cache.put(('metadata', 3), 3, 500)
    cache.configure_working(1600, 1600)
    cache.reserve('test', 800)
    assert counts['ram_evictions'] == 3
    assert counts['ram_evicted_matrix_capacity'] == counts['ram_evicted_capacity'] == 1
    assert counts['ram_evicted_working_budget'] == 1
    assert counts['ram_miss_empty'] == counts['ram_miss_not_resident'] == 1
    cache.host = SimpleNamespace(available=lambda: 1500, replace=lambda *args: False)
    assert cache.put(('matrix', 4), 4, 150) == 4
    assert counts['ram_admission_host_budget'] == 1
    assert not cache.matrices and not cache.entries and cache.matrix_bytes == cache.size == 0

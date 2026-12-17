import pickle

import numpy as np
import pytest

from benchmarks import benchmark_recognition_retained as retained
from stash_ai.recognition.body_global_search import Evidence, exact_pairs
from stash_ai.recognition.body_global import banks
from stash_ai.recognition.body_parallel import _ordered_compare
from stash_ai.recognition.body_reads import scene_batch, batch_size
from stash_ai.recognition.compute import compute_scope
from stash_ai.recognition.database import FaceDatabase
from tests.test_recognition_body_scaling import fixture, configuration, scene


def test_first_minimum_includes_nonvoters_after_domain_adjustment():
    arrays = np.array([[1.,0.],[0.,1.]], dtype='<f4')
    result = _ordered_compare(arrays, arrays, [1,0], [1,0], (.125, ['full','masked'], ['full','masked']))
    assert result == (1., -.125)
    assert pickle.loads(pickle.dumps(result)).indices == (0,1)


@pytest.mark.parametrize('workers,cache_bytes', [(1,0), (1,1<<20), (3,1<<20)])
def test_original_core_position_survives_cache_and_streaming(tmp_path, monkeypatch, workers, cache_bytes):
    from stash_ai.recognition import body_domain_audit
    monkeypatch.setattr(body_domain_audit, 'global_minimum', lambda *_: pytest.fail('unexpected replay'))
    monkeypatch.setattr('stash_ai.recognition.compute.available_cpus', lambda:4)
    cfg, state = fixture(tmp_path, [[1,0],[1,0],[0,1]])
    try:
        db = state.connection
        bank = banks(db, cfg, 'scope','ns')
        ids = sorted(bank, key=lambda p: db.execute('SELECT scene FROM scans WHERE id=?',
                                                   (bank[p]['refs'][0]['scan'],)).fetchone()[0])
        a,b,outsider = ids
        extra = bank[outsider]['refs'][0]
        bank[b]['cores'].append([bank[b]['refs'][0],extra])
        cfg.data['execution']['rebuild_workers'] = workers
        stats = dict(body_witness_comparisons=0, face_witness_comparisons=0, embedding_reads=0,
                     score_cache_hits=0, candidate_pairs=1)
        evidence = Evidence(db,cfg,cache_bytes,stats)
        with compute_scope(cfg):
            baseline, = exact_pairs([(a,b)],bank,cfg,evidence)
            detailed, = exact_pairs([(a,b)],bank,cfg,evidence,trace_focus={a:1,b:1})
        proof = detailed.pop('input_pair')
        assert baseline == detailed and proof['right'] == extra['id']
        assert proof['adjusted'] == detailed['minimum'] and proof['status'] == 'measured'
    finally:
        state.__exit__(None,None,None)


def test_coordinator_batch_matrix_preserves_semantics(tmp_path, monkeypatch):
    cfg = configuration(tmp_path)
    monkeypatch.setattr('stash_ai.recognition.compute.available_cpus', lambda:4)
    with FaceDatabase(cfg.database) as state:
        for i in range(1,4):
            scene(state.connection, cfg, str(i))
        state.connection.commit()
    assert scene_batch.get() == 64
    result = retained.run(cfg, namespace='ns', all_scenes=True, workers=(1,2), read_batches=(1,128))
    assert scene_batch.get() == 64 and result['identical_semantics']
    assert len(result['summary']) == 8
    cold = [t for t in result['trials'] if t['mode'] == 'cold']
    assert len(cold) == 4
    for t in cold:
        readings = t['profile']['body_reads']
        assert all('worker_wall_seconds' not in r and 'read_cpu_seconds' in r for r in readings.values())
        if t['requested_workers'] > 1:
            assert all(s['worker_wall_seconds'] >= 0 for s in t['profile']['body_workers'].values())
    with pytest.raises(ValueError), batch_size(0):
        pass

import base64
import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from benchmarks import benchmark_mesh_contact as benchmark
from stash_ai.recognition.config import load
from stash_ai.recognition.detection_parameters import apply_edits


def samples(folder):
    lines = ['photo,person,n,x,y']
    for person, x in [('A', 1), ('B', 5)]:
        lines.extend(f'pair,{person},{y},{x},{y}' for y in range(10))
    (folder / 'points.csv').write_text('\n'.join(lines), encoding='utf-8-sig')
    return benchmark.annotations(folder)


def record(l, r):
    packed = np.packbits(np.ones((10, r-l), bool))
    return dict(bounds=[l, 0, r, 10], mask_valid=True,
                overlap_mask=base64.b64encode(packed).decode())


def test_reference_does_not_assign_a_merged_mask_twice(tmp_path):
    pairs = samples(tmp_path)
    (tmp_path / 'results').mkdir()
    saved = dict(dims=[8, 10], records=[record(0, 7), dict(record(4, 8), mask_valid=False)])
    (tmp_path / 'results' / 'pair_main.json').write_text(json.dumps(saved))
    metrics = benchmark.run(tmp_path, pairs)['totals']
    assert metrics['good'] == 0 and metrics['missing'] == metrics['spill'] == 1
    assert metrics['own'] == metrics['foreign'] == 10
    with pytest.raises(ValueError, match='outside'):
        benchmark.score([], pairs['pair'], (5, 10))


def test_profiles_and_live_scoring_keep_labels_out_of_detector(tmp_path, monkeypatch):
    import torch
    from stash_ai.recognition import sapiensid_backend
    config = load(Path(__file__).resolve().parents[1] / 'facial_recognition.yml', device='cuda')
    config, _ = apply_edits(config, {'pose.mask.backend': 'rfdetr_seg_large', 'pose.estimator.backend': 'pmpose'})
    modes = [benchmark.profile(config, name) for name in ('single', 'adaptive', 'dual')]
    for mode, cfg in zip(('single', 'adaptive', 'dual'), modes):
        flags = cfg.data['sapiensid']['pose']['refinement']
        assert flags['rf_contact_mesh_mode'] == mode
        assert flags['rf_negative_enabled'] and flags['rf_contact_mesh_mask_conditioning']
        assert all(flags['rf_contact_' + key] == (mode != 'single') for key in benchmark.SWITCHES)
    calls = []

    class Backend:
        def __init__(self, cfg, paths, *, load_detector, load_identity):
            assert not load_detector and not load_identity

        def detect(self, image, *, faces, force_pose):
            assert image.size == (8, 10) and faces == [] and force_pose
            self.frame_people = [dict(pose_refinement=r) for r in (record(4, 8), record(0, 3))]
            calls.append('predict')

        def close(self):
            calls.append('close')

    monkeypatch.setattr(sapiensid_backend, 'SapiensIDFaces', Backend)
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    for name in ('reset_peak_memory_stats', 'synchronize', 'max_memory_allocated'):
        monkeypatch.setattr(torch.cuda, name, lambda device: 42)
    (tmp_path / 'images').mkdir()
    (tmp_path / 'cache').mkdir()
    Image.new('RGB', (8, 10)).save(tmp_path / 'images' / 'pair.jpg')
    (tmp_path / 'cache' / 'pair.json').write_text(json.dumps(dict(dims=[8, 10], faces=[])))
    result = benchmark.run(tmp_path, samples(tmp_path), modes[-1])
    assert result['peak_cuda_allocated_bytes'] == 42
    assert result['totals']['good'] == 2 and result['totals']['foreign'] == 0
    assert calls == ['predict', 'close']

from contextlib import closing
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from stash_ai.recognition.config import plain
from tests.test_recognition_sapiens_pose import configuration, gaussian


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
def test_device_decode_matches_reference_across_edges_and_ill_conditioned_peaks(device):
    torch = pytest.importorskip('torch')
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('requires CUDA')
    from stash_ai.recognition.sapiens_pose_decode import decode_batch
    from stash_ai.recognition.profiling import pipeline_scope, pipeline_snapshot
    maps = np.tile(gaussian(), (2, 17, 1, 1))
    maps[0, :4] = [gaussian(0, 0), gaussian(191, 255), gaussian(191, 0), gaussian(0, 255)]
    maps[0, 4] = -1.
    maps[1, 5] = 0.
    # A horizontal ridge makes the Hessian singular along its length.
    maps[1, 3] = np.tile(gaussian()[120], (256, 1))
    maps[1, 3, 100, 80] += 1e-6
    crops = [(None, np.array([70, 100], np.float32), np.array([140, 200], np.float32))] * 2
    tensor = torch.from_numpy(maps).to(device)
    expected = decode_batch(tensor, crops, False)
    with pipeline_scope(True):
        actual = decode_batch(tensor, crops, True)
        counts = pipeline_snapshot()['counts']
    assert counts.get('sapiens_pose_decode_fallback_people', 0) == 1
    for (points, scores), (ref_points, ref_scores) in zip(actual, expected):
        np.testing.assert_allclose(points, ref_points, rtol=0., atol=0.01)
        np.testing.assert_array_equal(scores, ref_scores)
    tensor[0, 0, 0, 1] = -float('inf')
    with pytest.raises(ValueError, match='non-finite'):
        decode_batch(tensor[:1], crops[:1], True)


def test_raw_pose_reuse_after_mask_changes_and_numerical_contract_isolation(tmp_path):
    from stash_ai.recognition.cached_pose import RawSapiens
    from stash_ai.recognition.inference_cache import Store, using
    from stash_ai.recognition.inference_contracts import pose
    from stash_ai.recognition.person_signal import contract as evidence
    config = configuration(tmp_path)
    config.data['models']['device'] = 'cuda'
    calls = []
    def predict(frames):
        calls.append(len(frames))
        return [(np.zeros((len(boxes), 17, 2), np.float32), np.ones((len(boxes), 17), np.float32))
                for _, boxes in frames]
    backend = SimpleNamespace(predict_many=predict)
    with Image.new('RGB', (32, 32)) as image, closing(Store(tmp_path/'cache.sqlite', 2**20)) as store, using(store):
        def read(bounds):
            return RawSapiens(backend, config, 'cuda').predict(image, bounds)
        box = [[0, 0, 30, 30]]
        read(box)[1][:] = 0
        config.data['sapiensid']['pose']['refinement']['recover_prompt_points'] = True
        config.data['sapiensid']['pose']['deduplication']['enabled'] = True
        assert read(box)[1].all() and calls == [1]
        previous = pose(config), evidence(config)
        for option, value in [('sapiens_precision', 'fp16'), ('sapiens_device_decode', True), ('sapiens_coco17_head', True)]:
            config.data['execution'][option] = value
            current = pose(config), evidence(config)
            assert all(a != b for a, b in zip(previous, current))
            previous = current
            read(box)
        read([[1, 1, 30, 30]])
        image.putpixel((0, 0), (1, 2, 3))
        read(box)
    assert calls == [1] * 6


def test_sequential_pool_reuses_sapiens_within_byte_budget():
    from stash_ai.recognition.resident_models import Pool
    from stash_ai.recognition.sapiens_pose import SapiensPose
    moved = []
    weight = SimpleNamespace(numel=lambda: 8, element_size=lambda: 4)
    module = SimpleNamespace(parameters=lambda: [weight], buffers=lambda: [], to=moved.append)
    pose = SapiensPose(module, device='cuda', batch_size=4)
    pool = Pool(32)
    pool.put('pose_refiner', pose, 'cuda')
    assert pool.used == 32
    assert pool.take('pose_refiner', lambda: pytest.fail('weights reloaded'), 'cuda') is pose
    assert pool.used == 0 and moved == ['cpu', 'cuda']
    limited = Pool(31)
    limited.put('pose_refiner', pose, 'cuda')
    assert limited.used == 0 and not limited.parked


def test_benchmark_runs_recognition_without_publishing(tmp_path, monkeypatch):
    from benchmarks import benchmark_sapiens_pose as bench
    from tests.test_recognition_run import setup
    config, client, services, _ = setup(tmp_path, monkeypatch)
    def variants(config, directory, **kwargs):
        for name in ('baseline', 'repeat'):
            data = plain(config.data)
            data['execution']['profile_rebuild'] = True
            yield name, replace(config, data=data, database=directory / name / 'faces.sqlite3')
    monkeypatch.setattr(bench, 'variants', variants)
    result = bench.run(config, ['1'], {}, tmp_path, services=services)
    assert result['baseline']['vtt_seconds'] > 0
    assert result['repeat']['change_from_baseline']['changed_box_counts'] == 0
    assert client.writes == [] and not config.database.exists()


def test_yaml_experiment_matrix_varies_one_setting_and_isolates_storage(tmp_path):
    from benchmarks.benchmark_sapiens_pose import variants
    config = configuration(tmp_path)
    config.data['sapiensid']['enabled'] = True
    config.data['sapiensid']['collection']['enabled'] = True
    config.data['sapiensid']['pose']['refinement']['mask_sharpness'] = False
    before = plain(config.data)
    results = dict(variants(config, tmp_path))
    def settings(candidate):
        data = candidate.data
        return (data['sapiensid']['pose']['sapiens_variant'], data['sapiensid']['pose']['sapiens_batch_size'],
                data['models']['alignment_filter'], data['execution']['scan_cpu_workers'])
    assert {name: settings(value) for name, value in results.items()} == {
        'baseline': ('0.6b', 4, 'spline36', 8), '0.3b': ('0.3b', 4, 'spline36', 8),
        'batch-6': ('0.6b', 6, 'spline36', 8), 'lanczos4': ('0.6b', 4, 'lanczos4', 8),
        'workers-12': ('0.6b', 4, 'spline36', 12), 'coco17-head': ('0.6b', 4, 'spline36', 8)}
    assert [name for name, cfg in results.items() if cfg.data['execution']['sapiens_coco17_head']] == ['coco17-head']
    assert len({c.database for c in results.values()}) == len(results)
    assert plain(config.data) == before


def test_reordered_and_partial_cache_hits_reuse_individual_people(tmp_path):
    from stash_ai.recognition.cached_pose import RawSapiens
    from stash_ai.recognition.inference_cache import Store, using, many
    seen = []
    def predict(frames):
        result = []
        for image, boxes in frames:
            seen.extend(box[0] for box in boxes)
            values = np.asarray([box[0] for box in boxes], np.float32)
            scores = np.repeat(values[:, None], 17, axis=1)
            result.append((np.repeat(scores[:, :, None], 2, axis=2), scores))
        return result
    pose = RawSapiens(SimpleNamespace(predict_many=predict), configuration(tmp_path), 'cpu')
    a, b, c = [[v, 0, v+5, 5] for v in (1, 2, 3)]
    with Image.new('RGB', (12, 12)) as image, closing(Store(tmp_path/'cache', 2**20)) as store, using(store):
        many('raw_sapiens', pose.contract, [(image, [a, b])], predict)
        pose.predict(image, [a, b])
        seen.clear()
        points, scores = pose.predict(image, [b, c, a, b])
        assert seen == [3] and scores[:, 0].tolist() == [2, 3, 1, 2]
        assert points[:, 0, 0].tolist() == [2, 3, 1, 2]
        assert pose.predict(image, [c])[1][0, 0] == 3 and seen == [3]
        assert pose.predict(image, [])[0].shape == (0, 17, 2)


def test_prefetched_host_slots_preserve_pixels_and_order():
    from stash_ai.recognition.sapiens_pose_geometry import prepare, prepared_batches
    with Image.new('L', (35, 40), 155) as img:
        jobs = [(0, i, [i, 0, i+16, 25]) for i in range(5)]
        for batch, host, geometry in prepared_batches([(img, [])], jobs, 2, prefetch=True):
            for job, actual, (_, center, scale) in zip(batch, host, geometry):
                expected, c, s = prepare(img, job[2])
                np.testing.assert_array_equal(actual, expected)
                np.testing.assert_array_equal(center, c)
                np.testing.assert_array_equal(scale, s)


def test_compact_export_prunes_only_a_terminal_independent_head(tmp_path):
    torch = pytest.importorskip('torch')
    from benchmarks.benchmark_sapiens_head import compact
    from stash_ai.recognition.sapiens_pose_registry import COCO17_INDICES
    conv = torch.nn.Conv2d(3, 308, 1).eval()
    sample = torch.rand(2, 3, 8, 8)
    model = torch.jit.trace(conv, sample)
    output = tmp_path / 'compact.pt'
    expected = model(sample)[:, COCO17_INDICES].detach().clone()
    compact(model).save(str(output))
    actual = torch.jit.load(str(output))(sample)
    torch.testing.assert_close(actual, expected)
    coupled = torch.jit.trace(torch.nn.Sequential(conv, torch.nn.Softmax(dim=1)).eval(), sample)
    with pytest.raises(ValueError, match='operator'):
        compact(coupled)


def test_opt_in_head_uses_selected_channels_and_keeps_movable_weights(tmp_path, monkeypatch):
    torch = pytest.importorskip('torch')
    from stash_ai.recognition import sapiens_pose
    import torch.nn as nn
    config = configuration(tmp_path)
    model = nn.Sequential(nn.AvgPool2d(4), nn.Conv2d(3, 308, 1)).eval()
    file = tmp_path / 'model.pt'
    torch.jit.trace(model, torch.zeros((1, 3, 16, 16))).save(str(file))
    monkeypatch.setattr(sapiens_pose, 'asset', lambda _: file)
    with Image.new('RGB', (160, 200)) as image:
        expected = sapiens_pose.load(config, 'cpu').predict(image, [[0, 0, 160, 200]])
        config.data['execution']['sapiens_coco17_head'] = True
        compact = sapiens_pose.load(config, 'cpu')
        assert next(compact.resident_modules()[0].parameters()).shape[0] == 17
        actual = compact.predict(image, [[0, 0, 160, 200]])
        for a,b in zip(actual, expected):
            np.testing.assert_allclose(a, b, atol=.01, rtol=0.)

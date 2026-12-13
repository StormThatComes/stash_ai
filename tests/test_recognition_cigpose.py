"""COCO17 CIGPose-L integration, model safety and numerical contracts."""
from contextlib import closing
from dataclasses import replace
import hashlib
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from stash_ai.recognition import cigpose_pose, cigpose_registry as registry
from stash_ai.recognition.config import defaults, load, plain, validate
from stash_ai.recognition.pose_crop_policy import CropPolicy, wider_context


def configuration(tmp_path):
    path = tmp_path / 'recognition.yml'
    path.write_text('version: 2\nbody: {enabled: false}\nexecution: {gpu: {device: cpu}}\npose:\n'
                    '  estimator: {backend: cigpose_l, cigpose_l: {batch_size: 2}}\n')
    config = load(path)
    return replace(config, data=plain(config.data))


@pytest.mark.parametrize('name,value', [
    ('cigpose_batch_size', False), ('cigpose_batch_size', 0), ('cigpose_batch_size', 17),
    ('cigpose_batch_size', 1.5), ('cigpose_directory', None), ('cigpose_directory', ' '),
    ('cigpose_directory', '\0'),
])
def test_bad_options(name, value):
    data = defaults()
    data['sapiensid']['pose'][name] = value
    with pytest.raises(ValueError, match=name):
        validate(data)


def test_tuning_export_and_inactive_settings(tmp_path):
    from stash_ai.recognition.tune_editor import Settings, CHOICES
    from stash_ai.recognition.config_export import export_data
    from stash_ai.recognition.detection_point_details import score_kind, probability_kind
    config = configuration(tmp_path)
    assert 'cigpose_l' in CHOICES['pose.estimator.backend']
    settings = Settings(config)
    assert {'pose.estimator.cigpose_l', 'pose.estimator.first_pass', 'pose.mask',
            'pose.deduplication'} <= set(settings.groups())
    settings.edit('pose.estimator.cigpose_l.batch_size', '6')
    settings.edit('pose.estimator.cigpose_l.directory', 'checkpoints')
    settings.edit('pose.detector.backend', 'rfdetr_xl')
    settings.edit('pose.mask.enabled', 'true')
    settings.edit('pose.mask.backend', 'rfdetr_seg_large')
    settings.edit('pose.mask.rf_mask_first', 'true')
    settings.edit('pose.mask.rf_rotation', 'targeted')
    settings.edit('pose.deduplication.enabled', 'true')
    edited = settings.effective()
    pose = export_data(edited, absolute_paths=True)['sapiensid']['pose']
    assert pose['cigpose_directory'] == str(tmp_path / 'checkpoints')
    assert pose['cigpose_batch_size'] == 6 and pose['batch_size'] == 4
    assert pose['refinement']['rf_mask_first'] and pose['deduplication']['enabled']
    assert pose['refinement']['rf_rotation'] == 'targeted'
    assert score_kind('cigpose_l') == 'SimCC confidence'
    assert probability_kind('cigpose_l', True) == 'confidence proxy'
    config.data['execution']['cigpose_precision'] = 'fp16'
    with pytest.raises(ValueError, match='requires CUDA'):
        validate(config.data)


def contracts(config):
    from stash_ai.recognition.person_signal import contract
    from stash_ai.recognition.body_observations import contract as body
    from stash_ai.recognition.sapiensid_backend import identity_contract
    from stash_ai.recognition.inference_contracts import pose
    return contract(config), body(config), identity_contract(config), pose(config)


def test_cigpose_precision_geometry_and_historical_contracts(tmp_path):
    config = configuration(tmp_path)
    pose = config.data['sapiensid']['pose']
    first = contracts(config)
    assert registry.SHA256 in str(first[2])
    pose.update(cigpose_batch_size=16, cigpose_directory='custom', pmpose_presence_threshold=.99)
    assert contracts(config) == first
    config.data['execution']['cigpose_precision'] = 'bf16'
    second = contracts(config)
    pose['first_pass_resize'] = 'native'
    third = contracts(config)
    assert all(a != b and b != c for a, b, c in zip(first, second, third))
    pose['backend'] = 'pmpose'
    old = contracts(config)
    del pose['cigpose_directory'], pose['cigpose_batch_size'], config.data['execution']['cigpose_precision']
    assert contracts(config) == old
    assert all(a != b for a, b in zip(old, first))


def test_install_verifies_checkpoint_and_respects_offline(tmp_path, monkeypatch):
    torch = pytest.importorskip('torch')
    from stash_ai.recognition import cigpose_network, sapiensid_downloads
    config = configuration(tmp_path)
    config.data['models']['download_missing'] = False
    with pytest.raises(FileNotFoundError, match='download_missing'):
        cigpose_pose.load(config, 'cpu')
    config.data['models']['download_missing'] = True
    target = config.model_dir / 'cigpose_l' / registry.SOURCE_REVISION / registry.NAME
    seed = tmp_path / 'seed'
    torch.save({'state_dict': torch.nn.Linear(2, 3).state_dict()}, seed)
    raw = seed.read_bytes()
    monkeypatch.setattr(registry, 'SIZE', len(raw))
    monkeypatch.setattr(registry, 'SHA256', hashlib.sha256(raw).hexdigest())
    calls = []

    def install(url, path, size, checksum, *, label):
        calls.append((url, path, size, checksum, label))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)

    monkeypatch.setattr(sapiensid_downloads, 'install', install)
    monkeypatch.setattr(cigpose_network, 'CIGPoseL', lambda: torch.nn.Linear(2, 3))
    model = cigpose_pose.load(config, 'cpu')
    assert not model.model.training and model.batch_size == 2
    assert calls == [(registry.URL, target, registry.SIZE, registry.SHA256, 'CIGPose-L')]
    monkeypatch.setattr(cigpose_network, 'CIGPoseL', lambda: torch.nn.Linear(2, 4))
    with pytest.raises(RuntimeError, match='size mismatch'):
        cigpose_pose.load(config, 'cpu')
    target.write_bytes(b'x' * len(raw))
    with pytest.raises(ValueError, match='SHA256'):
        cigpose_pose.load(config, 'cpu')
    assert len(calls) == 1


class Peaks:
    def __init__(self):
        self.calls = []

    def __call__(self, x):
        import torch
        assert torch.is_inference_mode_enabled()
        normal, mirror = x.chunk(2)
        assert torch.equal(normal.flip(-1), mirror)
        assert tuple(normal.shape[1:]) == (3, 384, 288)
        self.calls.append(len(normal))
        # Unmirrored person view has a peak for joint 1 on each axis.
        # The mirror uses the opposite anatomical index, reversed only along x.
        scores = []
        for width, peak in [(576, 288), (768, 384)]:
            v = torch.full((len(x), 17, width), -.25)
            v[:len(normal), 1, peak] = .65
            v[len(normal):, 2, width - 1 - peak if width == 576 else peak] = .95 if width == 576 else .75
            # Padding and non-positive peaks cannot create a valid joint.
            v[:, 0, 0] = 2.
            scores.append(v)
        return scores


def test_flip_batches_native_coordinates_padding_and_invalid_boxes():
    pytest.importorskip('torch')
    from stash_ai.recognition.profiling import pipeline_scope, pipeline_snapshot
    net = Peaks()
    pose = cigpose_pose.CIGPose(net, device='cpu', batch_size=2, first_pass=CropPolicy('native', 'white'))
    with Image.new('RGB', (250, 300)) as image, pipeline_scope(True):
        a, empty, b = pose.predict_many([(image, [[0, 0, 100, 200]]), (image, []),
                                         (image, [[50, 20, 150, 220], [70, 0, 170, 200]])])
        assert net.calls == [2, 1]
        assert empty[0].shape == (0, 17, 2)
        np.testing.assert_array_equal(a[0][0, 1], [50, 100])
        np.testing.assert_array_equal(b[0][:, 1], [[100, 120], [120, 100]])
        assert a[1][0, 1] == pytest.approx(.7)
        assert np.count_nonzero(a[1]) == 1 and (a[0][0, 0] == -1).all()
        counts = pipeline_snapshot()['counts']
        assert counts['cigpose_batch_1'] == counts['cigpose_batch_2'] == 1
        for invalid in [[0, 0, 1], [1, 1, 1, 2], [0, 0, np.inf, 2], [300, 10, 410, 110]]:
            with pytest.raises(ValueError):
                pose.predict(image, [invalid])
        assert net.calls == [2, 1]


def test_simcc_outputs_reject_nonfinite_and_non_coco():
    torch = pytest.importorskip('torch')
    geometry = [(np.zeros(2), 1., None)]
    with pytest.raises(ValueError, match='COCO17'):
        cigpose_pose._decode([torch.empty(2, 14, n) for n in (576, 768)], geometry)
    axes = [torch.ones(2, 17, n) for n in (576, 768)]
    axes[1][1, 3, 10] = torch.inf
    with pytest.raises(ValueError, match='non-finite'):
        cigpose_pose._decode(axes, geometry)


def test_raw_pose_cache_isolates_context_and_reuses_mask_edits(tmp_path):
    from stash_ai.recognition.cached_pose import RawCIGPose
    from stash_ai.recognition.inference_cache import Store, using
    config = configuration(tmp_path)
    calls = []

    def predict(frames):
        calls.append(len(frames))
        return [(np.zeros((1, 17, 2), np.float32), np.ones((1, 17), np.float32)) for _ in frames]

    model = SimpleNamespace(predict_many=predict)
    with closing(Store(tmp_path/'cache.sqlite', 2**20)) as store, using(store), Image.new('RGB', (50, 60)) as image:
        def read():
            return RawCIGPose(model, config, 'cpu').predict(image, [[0, 0, 50, 60]])
        read()[1][:] = 0
        config.data['sapiensid']['pose']['refinement']['rf_min_joints'] = 7
        assert read()[1].all() and calls == [1]
        with wider_context():
            read()
            config.data['sapiensid']['pose']['first_pass_resize'] = 'native'
            read()
        read()
    assert calls == [1, 1, 1]


@pytest.mark.parametrize('lazy', [True, False])
def test_rf_first_rotation_and_unmeasured_visibility(tmp_path, monkeypatch, lazy):
    pytest.importorskip('torch')
    from contextlib import nullcontext
    from stash_ai.recognition import resident_models, sam_pose2seg, sapiensid_backend as backend
    from stash_ai.recognition.profiling import pipeline_scope, pipeline_snapshot
    from tests.test_recognition_pose_refinement import BOX
    from tests.test_recognition_rfdetr_mask_admission import Instances, mask

    config = configuration(tmp_path)
    settings = config.data['sapiensid']['pose']
    settings.update(detector='rfdetr_xl', pmpose_presence_threshold=1., pmpose_visibility_threshold=1.)
    settings['refinement'].update(enabled=True, backend='rfdetr_seg_large', rf_mask_first=True,
                                  rf_rotation='quarter', rf_local_retry=False, pose_second_pass=False)
    validate(config.data)
    net = Peaks()
    raw = cigpose_pose.CIGPose(net, device='cpu', batch_size=2, first_pass=CropPolicy('fit', 'white'))
    monkeypatch.setattr(backend, 'load_pose', lambda _: SimpleNamespace())
    monkeypatch.setattr(cigpose_pose, 'load', lambda *args: raw)
    monkeypatch.setattr(sam_pose2seg, 'load', lambda *args: Instances([(4, mask(), .99)], settings['refinement']))
    with resident_models.scope(config) if lazy else nullcontext(), pipeline_scope(True):
        detector = backend.SapiensIDFaces(config, {}, load_identity=False, load_detector=False)
        with closing(detector), Image.new('RGB', (160, 100)) as image:
            result = detector.pose_refiner.predict(image, [BOX])
            person = detector._people([BOX], [.94], *result)[0]
            assert person['keypoint_score_kind'] == 'simcc_confidence'
            assert not person['keypoint_visibility_measured']
            assert 'keypoint_presence' not in person
            assert 'rf_seed' in person['pose_refinement']
            counts = pipeline_snapshot()['counts']
            assert counts['refinement_retry_jobs_rf_rotation'] == 3
            assert sum(net.calls) == 4


def test_real_head_keeps_graphs_independent_and_matches_checkpoint_shapes():
    torch = pytest.importorskip('torch')
    from stash_ai.recognition.cigpose_network import CIGPoseL, Head
    with torch.device('meta'):
        model = CIGPoseL()
        assert model.backbone(torch.empty(2, 3, 384, 288)).shape == (2, 1024, 12, 9)
        assert not any(key.endswith(('.edges', '.pool', '.expand')) for key in model.state_dict())
    with torch.random.fork_rng(devices=[]), torch.inference_mode():
        torch.manual_seed(151)
        head = Head().eval()
        inputs = torch.randn(2, 1024, 12, 9)
        combined = head(inputs)
        assert [tuple(x.shape) for x in combined] == [(2, 17, 576), (2, 17, 768)]
        single = head(inputs[:1])
        for batch, one in zip(combined, single):
            torch.testing.assert_close(batch[:1], one, atol=2e-5, rtol=2e-5)

"""First-pass geometry tests shared by the three top-down adapters."""
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from stash_ai.recognition.pose_box_crop import BoxCrop, mask_padding
from stash_ai.recognition.pose_crop_policy import CropPolicy, wider_context


@pytest.mark.parametrize('mode', ['fit', 'native'])
def test_public_crop_reads_only_detector_pixels_and_maps_resize_centres(mode):
    source = np.full((32, 54, 3), 202, dtype=np.uint8)
    source[5:15, 2:24] = np.arange(22, dtype=np.uint8)[None, :, None]
    layout = BoxCrop.build([1.2, 4.1, 24., 14.5], (54, 32), (43, 61), mode)
    assert layout.bounds == (2, 5, 24, 15)
    w, h = layout.extent
    assert (w, h) == ((43, 20) if mode == 'fit' else (22, 10))
    ox, oy = layout.offset
    canvas = layout.pixels(source, (255, 255, 255))
    assert np.all(canvas[:oy] == 255)
    assert not np.any(canvas == 202)
    if mode == 'native':
        np.testing.assert_array_equal(canvas[oy:oy+h, ox:ox+w], source[5:15, 2:24])
    center, span = layout.geometry()
    scale = span / (np.asarray(layout.size) - 1)
    middle = np.array([ox+(w-1)/2, oy+(h-1)/2])
    np.testing.assert_allclose(center - span/2 + middle*scale, [12.5, 9.5])
    if mode == 'native':
        np.testing.assert_array_equal(scale, [1, 1])


@pytest.mark.parametrize('size, extent', [((192, 256), (192, 74)), ((768, 64), (165, 64))])
def test_oversize_native_box_fits_both_edges(size, extent):
    box = BoxCrop.build([-10, 0, 301, 119], (281, 109), size, 'native')
    assert box.bounds == (0, 0, 281, 109) and box.extent == extent
    pixels = np.zeros((109, 281, 3), dtype=np.uint8)
    pixels[:, :2], pixels[:, -2:] = [255, 0, 0], [0, 0, 255]
    pixels[:2, 2:-2], pixels[-2:, 2:-2] = [0, 255, 0], [255, 255, 0]
    canvas = box.pixels(pixels, (255, 255, 255))
    x, y = box.offset
    w, h = extent
    content = canvas[y:y + h, x:x + w]
    np.testing.assert_array_equal(content[h//2, 0], [255, 0, 0])
    np.testing.assert_array_equal(content[h//2, -1], [0, 0, 255])
    np.testing.assert_array_equal(content[0, w//2], [0, 255, 0])
    np.testing.assert_array_equal(content[-1, w//2], [255, 255, 0])


def test_box_with_empty_intersection():
    with pytest.raises(ValueError, match='source pixel'):
        BoxCrop.build([340, 0, 341, 8], (281, 109), (192, 256), 'fit')


@pytest.mark.parametrize('mode, size', [('fit', (93, 85)), ('native', (29, 33))])
def test_filters_resample_rectangular_detector_pixels_before_padding(mode, size):
    import cv2
    from stash_ai.recognition.encoder_resize import DOWNSCALE, UPSCALE

    left, top, right, bottom = bounds = (3, 5, 65, 36)
    rng = np.random.default_rng(451)
    source = rng.integers(256, size=(45, 80, 3), dtype=np.uint8)
    rival = 255 - source
    crop = source[top:bottom, left:right]
    rival[top:bottom, left:right] = crop
    enlarging = mode == 'fit'
    methods = [m for m in UPSCALE if m != 'no_upscale'] if enlarging else DOWNSCALE
    outputs = set()
    for method in methods:
        policy = CropPolicy(mode, 'white', method if enlarging else 'spline36', 'area' if enlarging else method)
        layout = policy.box_crop(bounds, (80, 45), size)
        canvas = layout.pixels(source, 255)
        np.testing.assert_array_equal(canvas, layout.pixels(rival, 255))
        x, y = layout.offset
        w, h = layout.extent
        assert y > 0 and np.all(canvas[:y] == 255) and np.all(canvas[y+h:] == 255)
        content = canvas[y:y+h, x:x+w]
        outputs.add(content.tobytes())
        if method == 'bilinear':
            np.testing.assert_array_equal(content, cv2.resize(crop, (w, h), interpolation=cv2.INTER_LINEAR))
        if method == 'area':
            ref = cv2.resize(crop, (w, h), interpolation=cv2.INTER_AREA)
            np.testing.assert_allclose(content, ref, rtol=0, atol=1)
    assert len(outputs) == len(methods)


@pytest.mark.parametrize('width, method', [(49, 'spline36'), (435, 'lanczos3')])
def test_pose_and_body_resampling_agree_on_the_same_scanline(width, method):
    import torch
    from stash_ai.recognition.encoder_resize import BodyResize
    from stash_ai.recognition.sapiensid_v1 import square_resize

    stripe = np.random.default_rng(42).integers(256, size=width, dtype=np.uint8)
    source = np.broadcast_to(stripe[None, :, None], (17, width, 3))
    layout = CropPolicy('fit', 'white', method, method).box_crop((0, 0, width, 17), (width, 17), (384, 256))
    pose = layout.pixels(source, 255)[128, :, 0]
    square = torch.from_numpy(stripe.astype(np.float32)/255).expand(1, width, width)
    body = square_resize(square, fill=1, resize=BodyResize(method, method))
    np.testing.assert_allclose(pose, body[0, 192].numpy()*255., rtol=0, atol=.501)


def test_no_upscale_and_native_use_the_same_pixels_for_small_and_oversized_boxes():
    rng = np.random.default_rng(15)
    source = rng.integers(256, size=(103, 210, 3), dtype=np.uint8)
    bounds = (4, 2, 205, 99)
    for size in ((192, 256), (768, 1024)):
        native = CropPolicy('native', 'white', 'spline36', 'area').box_crop(bounds, (210, 103), size)
        equivalent = CropPolicy('fit', 'white', 'no_upscale', 'area').box_crop(bounds, (210, 103), size)
        canvas = native.pixels(source, 255)
        np.testing.assert_array_equal(equivalent.pixels(source, 255), canvas)
        x, y = native.offset
        w, h = native.extent
        if size == (768, 1024):
            np.testing.assert_array_equal(canvas[y:y+h, x:x+w], source[2:99, 4:205])
        else:
            assert w == 192 and native.bounds == bounds


def test_heatmaps_exclude_padding_per_person_even_for_a_substride_box():
    torch = pytest.importorskip('torch')
    wide = BoxCrop.build([10, 10, 38, 17], (40, 40), (32, 32), 'fit')
    thin = BoxCrop.build([0, 0, 1, 1], (40, 40), (32, 32), 'native')
    maps = torch.ones(3, 17, 8, 8)
    actual = mask_padding(maps, [wide, thin, None])
    assert not actual[0, :, 0].any() and actual[0, :, 3].all()
    assert not actual[1].any() and actual[2].all() and maps.all()
    maps[0, 0, 0, 0] = float('inf')
    assert not mask_padding(maps, [wide, thin, None])[0, 0, 0, 0].isfinite()
    with pytest.raises(ValueError, match='heatmap dimensions'):
        mask_padding(maps[:1], [wide, thin])


class Heatmaps:
    """One off-person peak wins globally, a second peak lies on the real pixels."""
    def __init__(self, backend):
        self.backend = backend
        self.inputs = []

    def __call__(self, pixel_values, dataset_index=None):
        import torch
        self.inputs.append(pixel_values.detach().clone())
        batch = len(pixel_values)
        h, w = (256, 192) if self.backend == 'sapiens' else (64, 48)
        y, x = torch.meshgrid(torch.arange(h), torch.arange(w), indexing='ij')
        peak = torch.exp(-((x-(w-1)/2)**2 + (y-(h-1)/2)**2) / 5.) * .65
        maps = peak.repeat(batch, 17, 1, 1)
        maps[:, 0] = 0.
        maps[:, :, h//8, w//2-1:w//2+1] = 1.
        if self.backend == 'sapiens':
            return maps
        if self.backend == 'vitpose':
            return SimpleNamespace(heatmaps=maps)
        conf = torch.ones(batch, 17) * .85
        return maps, conf, conf.clone(), conf.clone()


def adapter(backend, model, policy):
    if backend == 'sapiens':
        from stash_ai.recognition.sapiens_pose import SapiensPose
        return SapiensPose(model, device='cpu', batch_size=2, compact_head=True, first_pass=policy)
    if backend == 'vitpose':
        from transformers import VitPoseImageProcessor
        from stash_ai.recognition.vitpose_pose import ViTPoseLarge
        return ViTPoseLarge(model, VitPoseImageProcessor(), device='cpu', batch_size=2, first_pass=policy)
    from stash_ai.recognition.pmpose_pose import PMPose
    return PMPose(model, device='cpu', batch_size=2, check_flip=True, first_pass=policy)


@pytest.mark.parametrize('backend', ['sapiens', 'vitpose', 'pmpose'])
@pytest.mark.parametrize('mode, width', [('fit', 95), ('native', 901)])
def test_filtered_model_input_changes_only_on_the_first_pass(backend, mode, width):
    torch = pytest.importorskip('torch')
    rng = np.random.default_rng(17)
    box = [5, 7, 5 + width, 54]
    pixels = rng.integers(256, size=(63, width + 10, 3), dtype=np.uint8)
    inputs = []
    with Image.fromarray(pixels) as img:
        for policy in (CropPolicy(mode, 'white'), CropPolicy(mode, 'white', 'spline36', 'area')):
            model = Heatmaps(backend)
            pose = adapter(backend, model, policy)
            pose.predict(img, [box])
            with wider_context():
                pose.predict(img, [box])
            inputs.append(model.inputs)
    assert not torch.equal(inputs[0][0], inputs[1][0])
    torch.testing.assert_close(inputs[0][1], inputs[1][1], rtol=0, atol=0)


@pytest.mark.parametrize('backend', ['sapiens', 'vitpose', 'pmpose'])
@pytest.mark.parametrize('mode, padding', [('fit', 'white'), ('native', 'model_mean')])
def test_first_pass_ignores_rival_image_and_padding_peaks_but_retry_sees_context(backend, mode, padding):
    torch = pytest.importorskip('torch')
    model = Heatmaps(backend)
    pose = adapter(backend, model, CropPolicy(mode, padding))
    box = [25, 68, 145, 108]
    with Image.new('RGB', (180, 160), 'blue') as a, Image.new('RGB', (180, 160), 'red') as b:
        for image in (a, b):
            image.paste((72, 81, 93), tuple(box))
        (xy, score, *_), other = pose.predict_many([(a, [box]), (b, [box])])
        np.testing.assert_array_equal(xy, other[0])
        torch.testing.assert_close(model.inputs[0][0], model.inputs[0][1])
        pad = model.inputs[0][0, :, 0, 0]
        if padding == 'white':
            assert (pad > 2.).all()
        else:
            assert pad.abs().max() < .01
        assert (xy[0, 0] == -1).all() and score[0, 0] == 0.
        # The secondary in-box maximum survives, mapped into the original cue.
        np.testing.assert_allclose(xy[0, 1], [84.5, 87.5], atol=3)
        assert score[0, 1] > .4
        with wider_context():
            pose.predict_many([(a, [box]), (b, [box])])
        assert not torch.equal(model.inputs[-1][0], model.inputs[-1][1])


def test_masked_and_unmasked_generic_jobs_use_separate_passes_and_keep_order():
    from stash_ai.recognition.pose_masks import ConfidencePose
    from stash_ai.recognition.pose_crop_policy import active_policy
    seen = []

    class Raw:
        def predict_many(self, jobs):
            seen.append((active_policy('first'), [tuple(boxes[0]) for _, boxes in jobs]))
            return [(np.full((len(boxes), 17, 2), boxes[0][0]), np.ones((len(boxes), 17))) for _, boxes in jobs]

    with Image.new('RGB', (16, 16)) as img:
        mask = np.ones((16, 16), bool)
        result = ConfidencePose(Raw()).predict_many([(img, [[3, 0, 9, 10]], [mask]), (img, [[1, 0, 7, 10]])])
    assert seen == [('first', [(1, 0, 7, 10)]), (None, [(3, 0, 9, 10)])]
    assert [r[0][0, 0, 0] for r in result] == [3, 1]


def test_vitpose_compact_and_reference_agree_for_offset_letterbox():
    torch = pytest.importorskip('torch')
    from transformers import VitPoseImageProcessor
    from stash_ai.recognition.vitpose_decode import compact, decode_letterboxes

    layout = BoxCrop.build([71, 23, 138, 64], (448, 252), (192, 256), 'native')
    processor = VitPoseImageProcessor()
    yy, xx = torch.meshgrid(torch.arange(64), torch.arange(48), indexing='ij')
    gaussian = torch.exp(-((xx - 24.3)**2 + (yy - 30.8)**2) / 4)
    maps = mask_padding(gaussian.repeat(1, 17, 1, 1), [layout])
    expected = decode_letterboxes(maps.clone(), [layout], processor)
    actual = compact(maps, [layout], processor, lambda: pytest.fail('unexpected fallback'), letterboxed=True)
    for array, reference in zip(actual, expected):
        np.testing.assert_allclose(array, reference, rtol=0, atol=.01)


@pytest.mark.parametrize('backend', ['sapiens', 'pmpose'])
def test_raw_cache_separates_first_and_contextual_outputs_for_identical_inputs(tmp_path, backend):
    from contextlib import closing
    from stash_ai.recognition.cached_pose import RawPMPose, RawSapiens
    from stash_ai.recognition.inference_cache import Store, using
    from stash_ai.recognition.pose_crop_policy import active_policy
    from tests.test_recognition_sapiens_pose import configuration

    config = configuration(tmp_path, backend=backend)
    settings = config.data['sapiensid']['pose']
    calls = []

    def predict(frames):
        calls.append(active_policy(settings['first_pass_padding']))
        return [(np.full((len(boxes), 17, 2), len(calls), np.float32), np.ones((len(boxes), 17), np.float32))
                for _, boxes, *_ in frames]

    def cache():
        model = SimpleNamespace(predict_many=predict)
        if backend == 'sapiens':
            return RawSapiens(model, config, 'cpu')
        return RawPMPose(model, 'cpu', first_pass=CropPolicy.from_settings(settings))

    with closing(Store(tmp_path/'cache.sqlite', 2**20)) as store, using(store), Image.new('RGB', (32, 32)) as img:
        def point():
            return cache().predict(img, [[4, 3, 27, 21]])[0][0, 0, 0]

        assert point() == point() == 1
        with wider_context():
            assert point() == 2
        assert point() == 1
        settings['first_pass_padding'] = 'model_mean'
        assert point() == 3
        with wider_context():
            assert point() == 2
    assert calls == ['white', None, 'model_mean']


def test_top_down_cache_and_evidence_depend_on_crop_but_single_stage_does_not():
    from stash_ai.recognition.config import defaults, validate
    from stash_ai.recognition.inference_contracts import pose, detector
    from stash_ai.recognition.person_signal import contract as evidence
    from stash_ai.recognition.sapiensid_backend import identity_contract
    data = defaults()
    config = SimpleNamespace(data=data)
    settings = data['sapiensid']['pose']
    def contracts():
        return pose(config), evidence(config), identity_contract(config)
    for backend in ('yolo', 'rtmo', 'sapiens', 'vitpose_plus_large', 'pmpose'):
        settings.update(backend=backend, detector='rtmo' if backend=='rtmo' else 'yolo',
                        first_pass_resize='fit', first_pass_padding='white',
                        first_pass_upscale='bilinear', first_pass_downscale='bilinear')
        initial, boxes = contracts(), detector(config)
        del settings['first_pass_upscale'], settings['first_pass_downscale']
        assert contracts() == initial
        settings['first_pass_upscale'] = 'spline36'
        enlarged = contracts()
        settings['first_pass_downscale'] = 'area'
        reduced = contracts()
        settings['first_pass_padding'] = 'model_mean'
        padded = contracts()
        settings['first_pass_resize'] = 'native'
        native = contracts()
        settings['first_pass_upscale'] = 'bicubic'
        assert contracts() == native
        settings.update(first_pass_resize='fit', first_pass_upscale='no_upscale')
        assert contracts() == native
        for before, after in zip((initial, enlarged, reduced, padded), (enlarged, reduced, padded, native)):
            if backend in ('yolo', 'rtmo'):
                assert before == after
            else:
                assert all(a != b for a, b in zip(before, after))
        assert detector(config) == boxes
    settings['first_pass_resize'] = 'stretch'
    with pytest.raises(ValueError, match='first_pass.resize'):
        validate(data)


@pytest.mark.parametrize('key, invalid', [('upscale', 'area'), ('downscale', 'no_upscale')])
def test_first_pass_rejects_an_invalid_filter_for_each_direction(key, invalid):
    from stash_ai.recognition.config import defaults, validate
    data = defaults()
    data['sapiensid']['pose'][f'first_pass_{key}'] = invalid
    with pytest.raises(ValueError, match=rf'pose\.estimator\.first_pass\.{key}'):
        validate(data)

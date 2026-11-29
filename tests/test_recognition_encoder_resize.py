"""Encoder resampling through recognition, the alignment audit and cache contracts."""
from types import SimpleNamespace

import cv2
import numpy as np
from PIL import Image
import pytest
import torch

from stash_ai.recognition.alignment_audit import _images
from stash_ai.recognition.aura import similarity_matrix
from stash_ai.recognition.config import defaults, validate
from stash_ai.recognition.encoder_resize import BodyResize, DOWNSCALE, FACE_FILTERS, warp_face
from stash_ai.recognition.inference_contracts import body_encoder, pose
from stash_ai.recognition.model_input_quality import face_input
from stash_ai.recognition.models import namespace
from stash_ai.recognition.onnx_recognizers import OnnxEmbeddingFaces
from stash_ai.recognition.person_signal import contract
from stash_ai.recognition.sapiensid_v1 import prepare_person_input, square_resize
from tests.helpers.recognition import FACE, textured_image


@pytest.mark.parametrize('method', FACE_FILTERS)
def test_lvface_audit_and_quality_use_the_exact_encoder_pixels(tmp_path, method):
    backend = object.__new__(OnnxEmbeddingFaces)
    backend.cv = cv2
    backend.recognizer_key = 'lvface_b'
    backend.alignment_filter = method
    matrix = similarity_matrix(FACE.landmarks)
    with textured_image() as source:
        tensor = backend.prepare_embedding(source, FACE)
        rgb = backend.embedding_pixels(tensor).round().astype(np.uint8)
        _images(source, FACE, matrix, np.ones((112, 112), bool), tmp_path/'face', method)
        with Image.open(tmp_path/'face-aligned.png') as aligned:
            np.testing.assert_array_equal(rgb, np.asarray(aligned))
        gray, *_ = face_input(source, FACE, [1, 0, 0, 0, 1, 0], method=method)
        np.testing.assert_allclose(gray, rgb @ np.array([.299, .587, .114]), atol=3e-5)


def test_spline36_samples_fractional_coordinates_and_black_border():
    image = np.zeros((112, 112, 3), np.uint8)
    image[:, :56] = 64
    image[:, 56:] = 192
    # Destination column 56 samples 55.5, and column 55 samples 54.5.
    matrix = np.array([[1., 0., .5], [0., 1., 0.]])
    out = warp_face(image, matrix, 'spline36')
    assert list(out[40, 54:59, 0]) == [67, 51, 128, 205, 189]
    assert out[40, 0, 0] == 32
    np.testing.assert_array_equal(warp_face(image, matrix - [[0, 0, .5], [0, 0, 0]], 'spline36'), image)


def test_no_upscale_centers_pixels_keypoints_and_mask_together():
    image = Image.new('RGB', (61, 120), (10, 20, 30))
    resize = BodyResize('no_upscale', 'area')
    batch, points, mask = prepare_person_input(image, [[0, 0], [60, 119]] + [[-1, -1]]*20, resize)
    left, top = (384-61)//2, (384-120)//2
    assert mask.sum() == image.width*image.height
    assert mask[0, top:top+120, left:left+61].all()
    recovered = ((batch[0, :, top, left]*.5+.5)*255).round().int()
    assert recovered.tolist() == [10, 20, 30]
    assert (batch[0, :, top, left-1] == 1.).all()
    np.testing.assert_allclose(points[0, :2]*384, [[left, top], [left+60, top+119]], atol=1e-5)
    assert (points[0, 2:] == -1).all()


@pytest.mark.parametrize('method', ['lanczos3', 'spline36', 'bicubic'])
def test_wide_filters_exclude_every_contributing_mask_hole(method):
    resize = BodyResize(method)
    impulse = torch.zeros(1, 128, 128)
    impulse[0, 64, 64] = 1
    invalid = square_resize(1-impulse, fill=0, resize=resize, support=True) == 0
    rgb = square_resize(.5+.4*impulse, fill=0, resize=resize)
    assert invalid.sum() > 4
    assert invalid[(rgb-.5).abs() > 1e-6].all()
    assert rgb.min() < .49 and rgb.max() > .89


@pytest.mark.parametrize('method', DOWNSCALE)
def test_large_crops_downscale_independently_of_upscale_policy(method):
    image = torch.arange(768, dtype=torch.float32).remainder(2).expand(1, 768, 768).contiguous()
    result = square_resize(image, fill=1, resize=BodyResize('no_upscale', method))
    assert result.shape == (1, 384, 384)
    torch.testing.assert_close(result[:, 6:-6, 6:-6], torch.full((1, 372, 372), .5), atol=1e-5, rtol=0)


def test_body_lanczos3_matches_pillow_float_reference_away_from_borders():
    rng = np.random.default_rng(17)
    source = rng.uniform(.25, .75, (79, 79)).astype(np.float32)
    actual = square_resize(torch.from_numpy(source)[None], fill=1, resize=BodyResize('lanczos3'))
    expected = np.asarray(Image.fromarray(source).resize((384, 384), Image.Resampling.LANCZOS))
    np.testing.assert_allclose(actual[0, 18:-18, 18:-18], expected[18:-18, 18:-18], atol=3e-6)


def test_no_upscale_one_pixel_uses_only_source_for_foreground_mask():
    source = Image.new('RGB', (1, 1), 'white')
    _, points, mask = prepare_person_input(source, [[0, 0]]*22, BodyResize('no_upscale'))
    assert mask.sum() == 1 and mask[0, 191, 191]
    assert torch.all(points * 384 == 191)


def test_native_audit_bounds_follow_no_upscale(tmp_path):
    from stash_ai.recognition.person_collection import audit_input
    source = Image.new('RGB', (63, 95))
    person = dict(bounds=[0, 0, 63, 95], keypoints=[[-1, -1]]*17)
    resize = BodyResize('no_upscale')
    detector = SimpleNamespace(
        resize=resize,
        observation_quality=lambda image, face: dict(person=person, identity_rejection=None),
        audit_input=lambda image, face: prepare_person_input(image, [[-1, -1]]*22, resize),
    )
    result = audit_input(detector, source, None, tmp_path/'person')
    assert result['annotations']['input_person_bounds'] == [160, 144, 223, 239]


def test_contracts_separate_embeddings_and_preserve_default_and_pose_evidence():
    data = defaults()
    config = SimpleNamespace(data=data)
    def contracts():
        return namespace(config), contract(config), body_encoder(config), pose(config)
    baseline = contracts()
    del data['models']['alignment_filter'], data['sapiensid']['model']['upscale'], data['sapiensid']['model']['downscale']
    assert contracts() == baseline
    data['models']['alignment_filter'] = 'spline36'
    assert contracts()[0] != baseline[0] and contracts()[1:] == baseline[1:]
    data['sapiensid']['model'].update(upscale='no_upscale', downscale='area')
    assert contracts()[1] != baseline[1] and contracts()[2] != baseline[2]
    assert contracts()[3] == baseline[3]


@pytest.mark.parametrize(('group', 'key', 'value'), [
    ('face', 'alignment_filter', 'lanczos3'), ('body', 'upscale', 'spline'),
    ('body', 'downscale', 'no_upscale')])
def test_invalid_interpolators_rejected_on_config_load(group, key, value):
    data = defaults()
    settings = data['models'] if group == 'face' else data['sapiensid']['model']
    settings[key] = value
    with pytest.raises(ValueError, match=key):
        validate(data)


@pytest.mark.parametrize('method', ['lanczos4', 'spline36'])
def test_accepted_sharpness_pixels_exclude_outside_source_impulse(method):
    from stash_ai.recognition.model_input_quality import project_masks
    rng = np.random.default_rng(59)
    pixels = rng.integers(32, 224, (160, 160, 3), dtype=np.uint8)
    mask = np.zeros((160, 160), bool)
    mask[37:113, 42:117] = True
    reference = face_input(Image.fromarray(pixels), FACE, [1, 0, 0, 0, 1, 0], method=method)
    support = project_masks(mask[None], [reference])[0]
    assert support.any()
    pixels[~mask] = 255
    altered = face_input(Image.fromarray(pixels), FACE, [1, 0, 0, 0, 1, 0], method=method)
    np.testing.assert_array_equal(altered[0][support], reference[0][support])
    torch_support = project_masks(torch.from_numpy(mask[None]), [reference], torch)
    np.testing.assert_array_equal(support, torch_support[0].numpy())


def test_body_sharpness_handoff_reuses_matching_encoder_pixels(monkeypatch):
    from stash_ai.recognition import sapiensid_v1 as model
    from stash_ai.recognition.model_input_quality import body
    from unittest.mock import Mock
    resize = BodyResize('no_upscale', 'area')
    prepare = Mock(wraps=model.preprocess)
    monkeypatch.setattr(model, 'preprocess', prepare)
    with Image.new('RGB', (19, 31), (36, 54, 81)) as image:
        body(image, resize=resize)
        model.prepare_person_input(image, [[-1, -1]]*22, resize)
        assert prepare.call_count == 1
        image.putpixel((2, 3), (36, 55, 81))
        model.prepare_person_input(image, [[-1, -1]]*22, resize)
        assert prepare.call_count == 2

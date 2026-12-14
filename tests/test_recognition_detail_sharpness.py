"""Regression cases for multiscale admission, spatial stability and Inspect pixels."""
import json
import sqlite3

import cv2
import numpy as np
from PIL import Image
import pytest

from benchmarks.benchmark_split_sharpness import samples
from stash_ai.recognition.blur_quality import measure
from stash_ai.recognition.model_input_quality import body, faces, project_masks
from stash_ai.recognition.sharpness_gates import failure, gate_quality, sql
from stash_ai.recognition.sharpness_preview import display_pixels, reconstruct
from tests.helpers.recognition import FACE, textured_image


def test_horizontal_smear_no_longer_gets_a_high_retry_motion_score():
    _, _, pixels, mask = next(row for row in samples({'twisted'}) if row[0] == 'twisted-1-face')
    mask[62:] = False
    y, x = np.indices(pixels.shape, np.float32)
    def score(p):
        return faces([(p.astype(np.float32), np.ones_like(mask), x, y)], mask[None])[0]
    original, blurred = score(pixels), score(cv2.blur(pixels, (15, 1)))
    assert original['detail_sharpness'] > 2 * blurred['detail_sharpness'] > 0
    retry = blurred['face_edge_retry']
    assert retry['fit_residual'] < .05 and retry['reason'] == 'unstable_spatial_fit'
    assert retry['motion_sharpness'] is None and gate_quality(blurred, 'split_with_retry') is blurred
    assert failure(blurred, dict(sharpness_mode='split_with_retry', min_sharpness=10.)) == 'sharpness'


def test_one_textured_tile_gives_no_multiscale_estimate():
    pixels = np.full((112,112), 100., np.float32)
    pixels[10:30, 10:30] = np.indices((20,20)).sum(axis=0)//3%2*180
    q = measure(pixels)
    assert q['detail_sharpness_tiles'] == 1 and q['detail_sharpness'] is None


@pytest.mark.parametrize('scope,profile,d_floor,r_floor,d,r,reason', [
    ('face', False, 8, 15, None, None, 'detail_evidence_missing'),
    ('face', False, 8, 15, None, 15, None),
    ('face', False, 8, 15, 0., 15, None),
    ('face', False, 8, 15, 0., 0., 'regional_sharpness'),
    ('face', False, 8, 15, 8, None, None),
    ('face', False, 8, 15, 7, 100, 'directional_sharpness'),
    ('face', False, 8, 15, 100, 14, 'regional_sharpness'),
    ('face', False, 8, 0, None, 100, 'detail_evidence_missing'),
    ('face', False, 0, 15, 100, None, 'detail_evidence_missing'),
    ('face', False, 0, 0, None, 0, None),
    ('face', False, 0, 0, 0, None, None),
    ('face', False, 0, 0, None, None, None),
    ('face', False, 0, 0, -1, 200, None),
    ('face', True, 0, 15, None, 100, None),
    ('face', True, 0, 15, None, None, None),
    ('face', True, 8, 0, None, None, 'detail_evidence_missing'),
    ('face', True, 0, 15, 0, 0, None),
    ('body', False, 8, 15, 7, 100, 'directional_sharpness'),
    ('body', False, 8, 15, 8, 0, None),
    ('body', False, 0, 0, None, 100, None),
    ('body', False, 0, 15, None, None, None),
    ('body', False, 8, 0, None, 100, 'detail_evidence_missing'),
    ('body', False, 8, 0, 0., 100, 'detail_evidence_missing'),
    ('body', False, 0, 15, 0, None, None),
])
def test_detail_requires_supported_evidence_in_scan_compact_replay_and_sql(scope, profile, d_floor, r_floor, d, r, reason):
    from stash_ai.recognition.pose_policy import compact_quality
    q = dict(face_profile=profile, directional_sharpness=d, directional_sharpness_angle=0,
             directional_sharpness_tiles=2, regional_sharpness=r, regional_sharpness_regions=2,
             focus_sharpness=100, motion_sharpness=100, sharpness_confidence=1.)
    settings = dict(sharpness_mode='detail', min_directional_sharpness=d_floor, min_regional_sharpness=r_floor)
    if scope == 'body':
        settings['max_edge_width_px'] = 0
    with sqlite3.connect(':memory:') as db:
        for scalar, cutoff in ((100, 0), (0, 100)):
            settings.update(min_sharpness=cutoff, profile_min_sharpness=cutoff)
            raw = json.dumps(dict(q, sharpness=scalar, detail_sharpness=scalar))
            for record in (raw, compact_quality(raw)):
                assert failure(json.loads(record), settings) == reason
                result, = db.execute('SELECT '+sql('o', settings)+' FROM (SELECT ? AS quality) o', (record,)).fetchone()
                assert bool(result) is (reason is None)


def test_zero_detail_floors_keep_anchor_views_usable_without_sharpness_measurements():
    from stash_ai.recognition.config import defaults, validate
    from stash_ai.recognition.pose_policy import quality_allows
    from stash_ai.recognition.sharpness_gates import active, policy
    config = defaults()
    grouping = config['clustering']
    grouping.update(anchor_view_matching=True, anchor_sharpness_mode='detail', max_anchor_pose_deviation=None)
    validate(config)
    assert not active(policy(grouping, 'anchor_', 'min_anchor_sharpness'))
    assert quality_allows({}, grouping, anchor=True)


def test_face_scan_query_and_anchor_use_their_own_detail_floors():
    from stash_ai.recognition.config import defaults
    from stash_ai.recognition.pose_policy import quality_allows, quality_sql
    from stash_ai.recognition.quality import blur_rejection
    config = defaults()
    config['detection'].update(measure_kim_blur=False, sharpness_mode='detail', min_sharpness=100, min_directional_sharpness=8)
    grouping = config['clustering']
    grouping.update(auxiliary_sharpness_mode='detail', auxiliary_min_directional_sharpness=8,
                    anchor_sharpness_mode='detail', anchor_min_directional_sharpness=15,
                    min_anchor_sharpness=99, min_auxiliary_sharpness=98, min_anchor_face_pixels=None,
                    min_auxiliary_face_pixels=None, min_anchor_visible_face_fraction=0, min_auxiliary_visible_face_fraction=0)
    with sqlite3.connect(':memory:') as db:
        for score, scan_reason, query_passes, anchor_passes in (
                (None, 'face_detail_evidence_missing', False, False),
                (7, 'face_directional_sharpness', False, False), (8, None, True, False), (15, None, True, True)):
            q = dict(sharpness=0, directional_sharpness=score, directional_sharpness_tiles=2, directional_sharpness_angle=0)
            assert blur_rejection(q, config['detection']) == scan_reason
            for anchor, passed in ((False, query_passes), (True, anchor_passes)):
                assert quality_allows(q, grouping, anchor=anchor) is passed
                result, = db.execute('SELECT '+quality_sql('o', grouping, anchor=anchor)+' FROM (SELECT ? AS quality) o',
                                     (json.dumps(q),)).fetchone()
                assert bool(result) is passed


@pytest.mark.parametrize('method', ['bilinear', 'bicubic', 'lanczos4', 'spline36'])
def test_frontal_profile_and_retry_preview_uses_recorded_input_and_exact_projected_mask(method):
    from stash_ai.recognition.visibility import prepare_measurement
    from stash_ai.recognition.face_edge_retry import measure as retry_fit
    from stash_ai.recognition.sharpness_preview import unpack_mask
    with textured_image() as frame:
        # Distinct recognizer pixels exercise the lossless alignCrop correction.
        rgb = np.random.default_rng(16).integers(0, 256, (112,112,3), np.uint8)
        prepared = prepare_measurement(frame, FACE, 0., recognition_pixels=rgb, method=method)
        _, region, _ = prepared
        item = prepared.sharpness_input
        q, = faces([item], region[None])
        record = json.loads(json.dumps(q['sharpness_preview']))
        mask = project_masks(region[None], [item])[0]
        np.testing.assert_array_equal(unpack_mask(q['sharpness_preview']['support'], mask.shape), mask)
        retry = retry_fit(item[0], mask)
        for profile in (True, False):
            q['face_profile'] = profile
            images = reconstruct(frame, 'face', record, retry)
            assert all(im.size == (112,112) for _, im in images)
            np.testing.assert_array_equal(images[0][1], display_pixels(item[0]))
            from base64 import b64decode
            from io import BytesIO
            with Image.open(BytesIO(b64decode(retry['preview_png']))) as coded:
                outside = np.asarray(coded) == 0
            assert np.array_equal(np.asarray(images[2][1])[outside, 0], np.asarray(images[0][1])[outside]//4)
        with pytest.raises(ValueError, match='differs'):
            reconstruct(frame, 'face', dict(q['sharpness_preview'], digest='bad'))


@pytest.mark.parametrize('masked', [False, True])
def test_body_preview_matches_measured_square_with_padding_and_encoder_mask(masked):
    from stash_ai.recognition.encoder_resize import BodyResize
    from stash_ai.recognition.sapiensid_v1 import preprocess
    from stash_ai.recognition.sharpness_preview import body_luminance
    with textured_image() as frame:
        crop = frame.crop((10, 4, 97, 113))
        mask = np.ones((crop.height,crop.width), bool)
        mask[:13] = False
        resize = BodyResize('no_upscale', 'area')
        q = body(crop, mask, mask if masked else None, resize)
        images = reconstruct(crop, 'body', json.loads(json.dumps(q['sharpness_preview'])), body_mask=mask)
        with pytest.raises(ValueError, match='differs'):
            reconstruct(crop, 'body', q['sharpness_preview'], body_mask=~mask)
        rgb = np.asarray(crop).copy()
        if masked:
            rgb[~mask] = 127
        expected = body_luminance(preprocess(Image.fromarray(rgb), resize)[0]).numpy()
        np.testing.assert_array_equal(images[0][1], display_pixels(expected))
        assert [label.split(' ·')[0] for label, _ in images] == ['Encoder luminance', 'Primary', 'Interior', 'Outline (diagnostic only)']
    assert all(image.size == (384,384) for _, image in images)


@pytest.mark.parametrize('method', ['bilinear', 'spline36'])
def test_inspector_loads_rejected_face_from_its_verified_vtt_without_a_stored_crop(tmp_path, method):
    from stash_ai.recognition.inspection_crops import VttPreviews
    from stash_ai.recognition.sharpness_preview import load
    from tests.test_recognition_identity_inspector import vtt_fixture
    config, reader, client, _, address, _, _ = vtt_fixture(tmp_path, alignment_filter=method)
    detail = reader.detail('face', address)
    q = detail['admission']['sharpness']
    assert detail['rejection'] and q['sharpness_preview']
    previews = VttPreviews(config, client_factory=lambda: client)
    try:
        images, caption = load(previews, dict(kind='face', id=address), detail['scope'], q)
    finally:
        previews.close()
    assert 'verified' in caption and images[0][0].startswith('Source face box')
    assert images[1][1].size == (112,112) and images[2][1].size == (112,112)


def test_detail_mode_ignores_scalar_stage_and_profile_floors_and_versions_old_body_contract():
    from types import SimpleNamespace
    from stash_ai.recognition.config import defaults, effective_data
    from stash_ai.recognition.config_layout import v2_document
    from stash_ai.recognition.admission_report import sharpness_checks
    from stash_ai.recognition.body_observations import compatible_contracts, contract
    settings = defaults()
    settings['detection'].update(sharpness_mode='detail', min_sharpness=40., profile_min_sharpness=18.)
    settings['clustering'].update(anchor_sharpness_mode='detail', min_anchor_sharpness=50.)
    settings['sapiensid']['collection'].update(sharpness_mode='detail', min_sharpness=20.)
    _, loaded = effective_data(v2_document(settings))
    q = dict(detail_sharpness=20., sharpness=98., face_profile=True)
    assert failure(q, loaded['detection']) is None
    q.update(directional_sharpness=0, directional_sharpness_tiles=2, directional_sharpness_angle=90)
    assert failure(q, loaded['detection']) is None
    assert failure(dict(q, face_profile=False), loaded['detection']) is None
    rows = sharpness_checks(q, loaded['detection'], 'detection.')
    assert (rows[0]['parameter'], rows[0]['measured'], rows[0]['threshold']) == ('detection.sharpness_mode',None,0)
    assert rows[0]['status'] == 'disabled'
    c = SimpleNamespace(data=settings)
    assert contract(c, legacy_tile_fit=True) in compatible_contracts(c)[1:]
    settings['detection']['profile_min_sharpness'] = 101.
    _, loaded = effective_data(v2_document(settings))
    assert loaded['detection']['profile_min_sharpness'] == 101.
    previous = contract(c, legacy_detail_gate=True)
    strict = contract(c, detail_gate_version=2)
    assert len({previous, strict, contract(c)}) == 3
    assert {previous, strict} <= set(compatible_contracts(c)[1:])
    settings['sapiensid']['collection']['min_directional_sharpness'] = 8.
    assert contract(c, legacy_kim=True) == contract(c, detail_gate_version=2)
    assert contract(c) != contract(c, legacy_kim=True)


def test_excluding_body_masks_from_storage_preserves_scores_and_hides_mask_recipe():
    from types import SimpleNamespace
    from stash_ai.recognition.body_collection import inspection_quality
    config = SimpleNamespace(data={'sapiensid': {'storage': {'retain_body_masks': False}}})
    for method, recipe in [('sam_mask', {'support': 'measured'}), ('person_crop', {'masked_input': True})]:
        measured = dict(sharpness_method=method, sharpness_preview=recipe, detail_sharpness=32.)
        result = inspection_quality(measured, config)
        assert result['sharpness_preview'] is None and result['detail_sharpness'] == 32.
        assert measured['sharpness_preview'] == recipe


def test_jackknife_medians_equal_literal_spatial_omissions_including_ties():
    from stash_ai.recognition.split_blur import _jackknife
    rng = np.random.default_rng(42)
    widths = rng.integers(1, 7, (8, 24)).astype(np.float32)
    keep = rng.random(widths.shape) > .3
    out = _jackknife(widths, keep, np)
    for row in range(len(widths)):
        assert out[row, 0] == np.median(widths[row, keep[row]])
        for i in range(widths.shape[1]):
            mask = keep[row].copy()
            mask[i] = False
            assert out[row, i+1] == np.median(widths[row, mask])


def test_sharpness_tab_lazily_loads_verified_pixels_on_native_display(tmp_path):
    import os
    import time
    from types import SimpleNamespace
    tk = pytest.importorskip('tkinter')
    from tkinter import ttk
    from stash_ai.recognition.inspection_crops import VttPreviews
    from stash_ai.recognition.inspection_diagnostic_window import DiagnosticWindow
    from stash_ai.recognition.inspection_runtime import Worker
    from tests.test_recognition_identity_inspector import vtt_fixture
    try:
        root = tk.Tk()
    except tk.TclError:
        if os.getenv('STASH_AI_DESKTOP_TEST'):
            raise
        pytest.skip('Native display unavailable')
    config, reader, client, media, address, _, _ = vtt_fixture(tmp_path)
    detail = reader.detail('face', address)
    worker = Worker('test-sharpness-preview', resource=lambda: VttPreviews(config, client_factory=lambda:client))
    tabs = ttk.Notebook(root)
    tabs.pack()
    tabs.add(ttk.Frame(tabs), text='Decision')
    host = SimpleNamespace(row=dict(kind='face',id=address), tabs=tabs, preview_worker=worker,
                           scope=detail['scope'], window=root)
    try:
        DiagnosticWindow.sharpness_inputs(host, detail['admission']['sharpness'])
        root.update()
        assert worker.future is None and not media.calls
        tabs.select(1)
        end = time.monotonic()+10
        while not hasattr(host,'sharpness_photos') and time.monotonic()<end:
            root.update()
            worker.poll()
            time.sleep(.005)
        assert [p.width() for p in host.sharpness_photos][1:3] == [112,112]
        assert media.calls
    finally:
        worker.close()
        root.destroy()

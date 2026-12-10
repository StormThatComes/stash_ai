"""Regional texture on the encoder grid and the strict, face-only detail floor."""
import json
import sqlite3

import cv2
import numpy as np
import pytest

from stash_ai.recognition import face_texture
from stash_ai.recognition.admission_report import sharpness_checks
from stash_ai.recognition.pose_policy import compact_quality
from stash_ai.recognition.sharpness_details import comparison, texture_lines
from stash_ai.recognition.sharpness_gates import failure, sql
from stash_ai.recognition.sharpness_preview import _layers

FRONTAL = {'kind': 'frontal'}


def textured_face():
    y, x = np.indices((112, 112))
    medium = 25*np.cos(2*np.pi*x/9) + 25*np.cos(2*np.pi*y/8)
    fine = 9*np.cos(2*np.pi*x/3.2) + 9*np.cos(2*np.pi*y/3.2)
    return 120 + medium + fine


def test_fine_texture_separates_resolved_detail_from_high_contrast_blur():
    image = textured_face()
    mask = np.ones(image.shape, bool)
    def score(luminance):
        return face_texture.measure(luminance, mask, FRONTAL)['texture_sharpness']
    sharp = score(.3*image + 40)
    assert sharp == pytest.approx(score(image), abs=.001)
    assert sharp > score(cv2.GaussianBlur(image, (0, 0), 1.6)) * 4
    for kernel in ((5, 1), (1, 5)):
        assert sharp > score(cv2.blur(image, kernel))
    y, x = np.indices(image.shape)
    for smooth in (np.full(image.shape, 127.), 80 + .2*x + .6*y,
                   np.random.default_rng(128).normal(110, 5, image.shape)):
        assert score(smooth) == 0.


def test_masks_exclude_holes_and_exterior_from_both_noise_and_texture():
    image = textured_face()
    mask = np.zeros(image.shape, bool)
    mask[38:65, 20:93] = True
    mask[50:55, 37:44] = False
    q = face_texture.measure(image, mask, FRONTAL)
    regions = q['face_texture']['regions']
    assert q['texture_sharpness_regions'] == 2
    assert q['texture_sharpness'] == min(regions[eye]['score'] for eye in ('image_left_eye', 'image_right_eye'))
    assert 8 <= regions['image_left_eye']['patches'] < regions['image_left_eye']['possible']
    assert regions['mouth']['patches'] == 0 and regions['mouth']['score'] is None
    altered = np.where(mask, image, np.random.default_rng(192).uniform(0, 255, image.shape))
    assert face_texture.measure(altered, mask, FRONTAL) == face_texture.measure(np.where(mask, image, np.nan), mask, FRONTAL) == q
    assert any('patches' in line for line in texture_lines(q))
    _, colors = _layers(image.astype(np.uint8), mask, None, texture=FRONTAL)[-1]
    rgb = np.asarray(colors)
    _, _, sampled = face_texture.centers(FRONTAL, mask)
    np.testing.assert_array_equal(np.any(rgb != rgb[:, :, :1], axis=2), sampled != 0)
    assert all('Fine texture' not in title for title, _ in _layers(image.astype(np.uint8), mask, None, FRONTAL))

    image[:, 55:] = 127
    assert face_texture.measure(image, mask, FRONTAL)['texture_sharpness'] == 0.
    mask[:, 55:] = False
    only_one = face_texture.measure(image, mask, FRONTAL)
    assert only_one['texture_sharpness_regions'] == 1 and only_one['texture_sharpness'] is None


def test_profile_uses_one_projected_eye_and_independent_visible_regions():
    from stash_ai.recognition.model_input_quality import faces
    from stash_ai.recognition.models import checked_detection
    from stash_ai.recognition.visibility import prepare_measurement
    from tests.helpers.recognition import textured_image
    profile = checked_detection([16,16,128,128,78,60,82,60,83,84,76,108,88,108,.99])
    with textured_image() as frame:
        prepared = prepare_measurement(frame, profile, 0.)
    item = prepared.sharpness_input
    _, support, _ = prepared
    q, = faces([item], support[None])
    assert q['face_texture']['layout'] == 'profile'
    assert set(q['face_texture']['regions']) == {'eye', 'nose', 'mouth'}
    assert q['texture_sharpness_regions'] == 3 and q['texture_sharpness'] is not None
    geom = q['sharpness_preview']['texture_layout']
    matrix = np.array(q['sharpness_preview']['matrix'])
    projected = np.mean(profile.landmarks[:2], axis=0) @ matrix[:, :2].T + matrix[:, 2]
    np.testing.assert_allclose(geom['centers'][0], projected)
    degenerate = dict(kind='profile', centers=[[60, 60]]*3)
    assert face_texture.measure(item[0], np.ones(item[0].shape, bool), degenerate)['texture_sharpness'] is None


@pytest.mark.parametrize('score,regions,profile,floor,reason', [
    (None, 0, False, 8, 'texture_sharpness_unavailable'), (90, 1, False, 8, 'texture_sharpness_unavailable'),
    (True, 2, False, 8, 'texture_sharpness_unavailable'), (101, 2, False, 8, 'texture_sharpness_unavailable'),
    (90, 2.5, False, 8, 'texture_sharpness_unavailable'), (90, 4, True, 8, 'texture_sharpness_unavailable'),
    (7.99, 2, False, 8, 'texture_sharpness'), (8, 2, True, 8, None), (20, 4, False, 8, None),
    (None, 0, False, 0, None)])
def test_texture_floor_agrees_across_scan_sql_compact_replay_and_inspect(score, regions, profile, floor, reason):
    q = dict(face_profile=profile, directional_sharpness=99, directional_sharpness_angle=0,
             directional_sharpness_tiles=3, regional_sharpness=99, regional_sharpness_regions=3,
             texture_sharpness=score, texture_sharpness_regions=regions)
    settings = dict(sharpness_mode='detail', min_texture_sharpness=floor, min_directional_sharpness=15)
    raw = json.dumps(q)
    with sqlite3.connect(':memory:') as db:
        for record in (raw, compact_quality(raw)):
            quality = json.loads(record)
            assert failure(quality, settings) == reason
            result, = db.execute('SELECT '+sql('o', settings)+' FROM (SELECT ? AS quality) o', (record,)).fetchone()
            assert bool(result) == (reason is None)
            texture = [r for r in sharpness_checks(quality, settings, 'detection.') if r['sharpness_metric'] == 'texture_sharpness']
            if floor:
                row, = texture
                assert row['status'] == ('fail' if reason else 'pass')
                if reason == 'texture_sharpness_unavailable':
                    assert 'requires a score' in comparison(row) and row['measured'] is None
            else:
                assert not texture


def test_texture_floor_is_independent_of_other_enabled_detail_floors_and_modes():
    from stash_ai.recognition.quality import blur_rejection
    settings = dict(sharpness_mode='detail', min_texture_sharpness=12, min_sharpness=0)
    assert blur_rejection({}, settings) == 'face_texture_sharpness_unavailable'
    assert failure({}, dict(settings, sharpness_mode='legacy')) is None
    assert failure({}, dict(settings, sharpness_mode='split_with_retry')) is None
    q = dict(texture_sharpness=12, texture_sharpness_regions=3)
    assert failure(q, settings) is None
    assert failure(q, dict(settings, min_directional_sharpness=8)) == 'detail_evidence_missing'
    row, = sharpness_checks(q, settings, 'detection.')
    assert row['sharpness_metric'] == 'texture_sharpness' and row['status'] == 'pass'


def test_scan_rejects_missing_masked_texture_even_when_the_ellipse_has_detail(tmp_path):
    from stash_ai.recognition.database import FaceDatabase
    from stash_ai.recognition.media import SpriteInput
    from stash_ai.recognition.scanning import scan_scene
    from tests.helpers.recognition import Backend, MediaClient, Visibility
    from tests.test_recognition_detection_quality import settings
    config = settings(tmp_path, sharpness_mode='detail', min_texture_sharpness=.01, min_visible_face_fraction=.5)
    client = MediaClient(count=1)
    with FaceDatabase(config.database) as state, SpriteInput(client, client.scene, config) as source:
        scan_scene(state, 'scope', client.scene, config, 'ns', source, Backend, visibility=Visibility())
        row, = state.connection.execute('SELECT quality, rejected, embedding FROM observations')
        assert row['rejected'] == 'face_texture_sharpness_unavailable' and row['embedding'] is None
        q = json.loads(row['quality'])
        assert q['texture_sharpness'] is None and q['texture_sharpness_regions'] == 0
        assert 'texture_layout' not in (q.get('sharpness_preview') or {})


def test_public_face_floors_apply_independently_and_refresh_old_scans(tmp_path):
    from types import SimpleNamespace
    from stash_ai.recognition.config import load, plain
    from stash_ai.recognition.merge_solver_domains import registry
    from stash_ai.recognition.pose_policy import quality_allows, quality_sql
    from stash_ai.recognition.scanning import scan_identity
    from stash_ai.recognition.sharpness_recovery import fingerprint_fields
    path = tmp_path/'quality.yml'
    path.write_text('version: 2\nface:\n  quality: {sharpness_mode: detail, min_texture_sharpness: 5}\n'
                    'matching:\n  face:\n    samples:\n      minimum: {sharpness_mode: detail, min_texture_sharpness: 8}\n'
                    '    anchors:\n      quality: {sharpness_mode: detail, min_texture_sharpness: 12}\n')
    config = load(path)
    assert 'min_texture_sharpness' not in config.data['sapiensid']['collection']
    assert '$.texture_sharpness_regions' in fingerprint_fields(config)
    domains = registry(config)
    assert domains['clustering.anchor_min_texture_sharpness'].high == domains['clustering.auxiliary_min_texture_sharpness'].high == 100
    previous = plain(config.data)
    del previous['detection']['min_texture_sharpness']
    assert scan_identity(config, 'test') != scan_identity(SimpleNamespace(data=previous), 'test')
    grouping = config.data['clustering']
    with sqlite3.connect(':memory:') as db:
        for value in (None, 5, 8, 12):
            q = dict(texture_sharpness=value, texture_sharpness_regions=2, pixels=250)
            assert (failure(q, config.data['detection']) is None) == (value is not None)
            for anchor, threshold in ((False, 8), (True, 12)):
                expected = value is not None and value >= threshold
                assert quality_allows(q, grouping, anchor=anchor) == expected
                raw, = db.execute('SELECT '+quality_sql('o', grouping, anchor=anchor)+' FROM (SELECT ? AS quality) o',
                                  (json.dumps(q),)).fetchone()
                assert bool(raw) == expected

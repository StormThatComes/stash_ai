"""Region coverage, photometric evidence and decision parity for faces and bodies."""
from contextlib import closing
import json
import sqlite3

import cv2
import numpy as np
from PIL import Image
import pytest

from stash_ai.recognition import regional_sharpness as regional
from stash_ai.recognition.admission_report import sharpness_checks
from stash_ai.recognition.encoder_resize import BodyResize
from stash_ai.recognition.model_input_quality import body
from stash_ai.recognition.pose_policy import compact_quality
from stash_ai.recognition.sharpness_details import comparison, regional_lines
from stash_ai.recognition.sharpness_gates import failure, sql
from stash_ai.recognition.sharpness_preview import _layers, reconstruct
from tests.helpers.recognition import FACE, textured_image

FRONTAL = {'kind': 'frontal'}


def texture(height=112, width=112):
    noise = np.random.default_rng(42).standard_normal((height, width)).astype(np.float32)
    smooth = cv2.GaussianBlur(noise, (0, 0), .85)
    return 127 + 70*smooth


def test_regional_detail_distinguishes_blur_with_contrast_changes_and_noise():
    gray = texture()
    mask = np.ones(gray.shape, bool)
    sharp = regional.measure(gray, mask, FRONTAL)
    soft = cv2.GaussianBlur(gray, (0, 0), 2.4)
    soft = 127 + 1.8*(soft-127)  # A high-contrast blurred edge is still blurred.
    soft += np.random.default_rng(22).normal(0, .8, gray.shape).astype(np.float32)
    blurred = regional.measure(soft, mask, FRONTAL)
    assert sharp['regional_sharpness_regions'] == blurred['regional_sharpness_regions'] == 4
    assert blurred['regional_sharpness'] < 15 < sharp['regional_sharpness']
    assert regional.measure(20 + .6*gray, mask, FRONTAL)['regional_sharpness'] == pytest.approx(
        sharp['regional_sharpness'], abs=.01)
    noise = np.random.default_rng(98).normal(120, 10, gray.shape).astype(np.float32)
    assert regional.measure(noise, mask, FRONTAL)['regional_sharpness'] is None


def test_region_coverage_mask_holes_overlay_and_one_sharp_feature():
    gray = texture()
    support = np.zeros(gray.shape, bool)
    support[40:65,22:88] = True
    support[47:53,39:43] = False
    result = regional.measure(gray, support, FRONTAL)
    assert result['regional_sharpness_regions'] == 2
    regions = result['regional_detail']['regions']
    assert 32 <= regions['image_left_eye']['pixels'] < regions['image_left_eye']['area']
    assert regions['mouth']['pixels'] == 0
    outside = gray.copy()
    outside[~support] = np.random.default_rng(5).uniform(0,255,(~support).sum())
    assert regional.measure(outside, support, FRONTAL) == result
    assert any('centers (' in line and '%' in line for line in regional_lines(result))
    label, overlay = _layers(gray.astype(np.uint8), support, None, FRONTAL)[-1]
    assert '5×5' in label
    _, labels = regional.region_labels(FRONTAL, support)
    eligible = (labels > 0) & regional.interior(support)
    rgb = np.asarray(overlay)
    assert np.array_equal(np.any(rgb != rgb[:,:,:1], axis=2), eligible)
    # A single eye cannot decide the entire observation.
    support[:,55:] = False
    result = regional.measure(gray, support, FRONTAL)
    assert result['regional_sharpness_regions'] == 1 and result['regional_sharpness'] is None


def test_frontal_face_uses_the_measured_encoder_and_profile_stays_unavailable():
    from stash_ai.recognition.model_input_quality import faces
    from stash_ai.recognition.models import checked_detection
    from stash_ai.recognition.visibility import prepare_measurement
    profile = checked_detection([16,16,128,128,78,60,82,60,83,84,76,108,88,108,.99])
    with textured_image() as image:
        for face, kind in ((FACE, 'frontal'), (profile, 'profile')):
            prepared = prepare_measurement(image, face, 0., method='spline36')
            _, mask, _ = prepared
            result, = faces([prepared.sharpness_input], mask[None])
            assert result['regional_detail']['layout'] == kind
            assert (result['regional_sharpness'] is not None) == (kind == 'frontal')
            images = reconstruct(image, 'face', json.loads(json.dumps(result['sharpness_preview'])))
            assert any(label.startswith('Regional ·') for label, _ in images) == (kind == 'frontal')


def joint_locations():
    points = [[-1.,-1.] for _ in range(17)]
    for index, point in ((0, (37,21)), (5, (36,57)), (9, (11,77)), (15, (51,108))):
        points[index] = list(point)
    return points


@pytest.mark.parametrize('upscale,head', [('bilinear', (193,68)), ('no_upscale', (192,153))])
def test_historical_body_recipe_replays_pose_regions_through_actual_square_resize(upscale, head):
    size = 73, 120
    resize = BodyResize(upscale)
    points = joint_locations()
    gray = texture(size[1], size[0]).clip(0,255).astype(np.uint8)
    with Image.fromarray(gray).convert('RGB') as image:
        result = body(image, resize=resize, points=points)
        recipe = json.loads(json.dumps(result['sharpness_preview']))
        assert 'regional_layout' not in recipe
        layout = recipe['regional_layout'] = regional.body_layout(points, image.size, resize)
        assert layout['kind'] == 'pose'
        assert tuple(layout['centers'][0][0]) == head
        assert 'regional_sharpness_regions' not in result
        assert reconstruct(image, 'body', recipe)[-1][0].startswith('Regional ·')


def test_body_sparse_pose_uses_only_a_supported_silhouette_and_skips_duplicate_parts():
    gray = texture(384,384)
    mask = np.zeros(gray.shape, bool)
    mask[160:260,190:209] = True  # A thin partial limb, away from the proposed joints.
    points = joint_locations()
    resize = BodyResize()
    layout = regional.body_layout(points, (384,384), resize, mask)
    assert layout == regional.body_layout(None, (384,384), resize, mask) == {'kind':'silhouette'}
    q = regional.measure(gray, mask, layout)
    assert q['regional_sharpness_regions'] == 4
    gray[~mask] = 235
    assert regional.measure(gray, mask, layout) == q
    smoothed = cv2.GaussianBlur(gray, (0,0), 2)
    assert regional.measure(smoothed, mask, layout)['regional_sharpness'] < q['regional_sharpness']
    duplicate = [[98, 98]] * 17
    layout = regional.body_layout(duplicate, (384,384), resize)
    assert regional.measure(gray, np.ones_like(mask), layout)['regional_sharpness_regions'] == 0
    assert regional.body_layout(None, (384,384), resize)['kind'] == 'unavailable'


def test_body_collection_shares_same_pixels_and_counts_each_pose(tmp_path):
    from stash_ai.recognition.body_collection import quality
    from stash_ai.recognition.inference_cache import Store, using
    settings = dict(min_person_pixels=1, min_keypoints=0, min_sharpness=0, max_overlap=1.)
    gray = texture(120,73).clip(0,255).astype(np.uint8)
    person = dict(bounds=[0,0,73,120], keypoints=joint_locations(), mask_usage={'sharpness':False})
    moved = dict(person, keypoints=[[-1,-1]]*17)
    with closing(Store(tmp_path/'cache.db', 4_000_000)) as store, using(store), Image.fromarray(gray) as image:
        full, _ = quality(image,person,[person],settings)
        empty, _ = quality(image,moved,[moved],settings)
        replay, _ = quality(image,person,[person],settings)
        assert replay == full
        assert empty['body_edge_width'] == full['body_edge_width']
        assert empty['keypoints'] == 0 < full['keypoints']
        assert full['body_edge_width']['interior']['reason'] == 'mask_disabled'
        missing = dict(person, mask_usage={'sharpness':True})
        unavailable, _ = quality(image,missing,[missing],settings)
        assert unavailable['body_edge_width']['interior']['reason'] == 'mask_unavailable'


@pytest.mark.parametrize('mode', ['legacy','detail','split','split_with_retry'])
def test_floors_on_full_compact_sql_and_inspect_evidence(mode):
    settings = dict(sharpness_mode=mode, min_sharpness=4., min_regional_sharpness=15.,
                    min_motion_sharpness=20., min_focus_sharpness=20.)
    from stash_ai.recognition.sharpness_recovery import METHOD
    retry = dict(method=METHOD, reason='estimated', fit_residual=.08, focus_sharpness=74.,
                 motion_sharpness=70., edge_counts=[10]*4, tile_counts=[3]*4)
    q = dict(sharpness=50., detail_sharpness=40., regional_sharpness=14.9, regional_sharpness_regions=2)
    with sqlite3.connect(':memory:') as db:
        for branch in ({}, dict(sharpness_confidence=.8,focus_sharpness=55.,motion_sharpness=70.),
                       dict(sharpness_split_reason='insufficient_edge_support',face_edge_retry=retry)):
            for patch in ({}, {'regional_sharpness':15.}, {'regional_sharpness':None},
                          {'regional_sharpness':True}, {'regional_sharpness':110.}, {'face_profile':True},
                          {'regional_sharpness_regions':1}, {'regional_sharpness_regions':True},
                          {'regional_sharpness_regions':2.5}, {'regional_sharpness_regions':5}):
                sample = dict(q, **branch, **patch)
                below_floor = not patch and mode in ('detail','split_with_retry')
                missing = mode == 'detail' and patch and patch not in ({'regional_sharpness':15.}, {'face_profile':True})
                reason = 'regional_sharpness' if below_floor else 'detail_evidence_missing' if missing else None
                for raw in (json.dumps(sample), compact_quality(json.dumps(sample))):
                    assert failure(json.loads(raw), settings) == reason
                    result, = db.execute('SELECT '+sql('o', settings)+' FROM (SELECT ? AS quality) o', (raw,)).fetchone()
                    assert bool(result) is (reason is None)
                checks = sharpness_checks(sample, settings, 'detection.')
                assert any(row['status']=='fail' for row in checks) is (reason is not None)
                if below_floor:
                    assert '2 supported regions' in comparison(checks[-1]) and '14.9 < 15' in comparison(checks[-1])


def test_one_sharp_feature_and_sharp_background_do_not_carry_a_soft_face():
    gray = texture()
    mask = np.ones(gray.shape, bool)
    _, labels = regional.region_labels(FRONTAL, mask)
    blurred = 127 + 2.5*(cv2.GaussianBlur(gray, (0,0), 2.8)-127)
    footprint = np.ones((5,5), np.uint8)
    protected = cv2.dilate((labels != 0).astype(np.uint8), footprint).astype(bool)
    mixed = np.where(protected, blurred, gray)
    eye = cv2.dilate((labels == 1).astype(np.uint8), footprint).astype(bool)
    mixed[eye] = gray[eye]
    q = regional.measure(mixed, mask, FRONTAL)
    scores = q['regional_detail']['regions']
    assert scores['image_left_eye']['score'] > 35
    assert q['regional_sharpness_regions'] == 4 and q['regional_sharpness'] < 15


def test_new_floor_in_existing_yaml_and_previous_body_contract(tmp_path):
    from types import SimpleNamespace
    from stash_ai.recognition.body_observations import contract, compatible_contracts
    from stash_ai.recognition.config import defaults, load
    from stash_ai.recognition.scanning import scan_identity
    old_yaml = tmp_path/'old.yml'
    old_yaml.write_text('version: 2\n')
    assert load(old_yaml).data['detection']['min_regional_sharpness'] == 0.
    assert load(old_yaml).data['sapiensid']['collection']['min_regional_sharpness'] == 0.
    current = SimpleNamespace(data=defaults())
    current.data['sapiensid']['enabled'] = True
    previous = SimpleNamespace(data=defaults())
    previous.data['sapiensid']['enabled'] = True
    previous.data['sapiensid']['collection'].pop('min_regional_sharpness')
    previous.data['sapiensid']['collection'].pop('max_edge_width_px')
    previous.data['detection'].pop('min_regional_sharpness')
    assert scan_identity(previous, 'test') != scan_identity(current, 'test')
    assert contract(previous) == contract(current, legacy_regional=True)
    assert contract(previous) != contract(current)
    assert contract(previous) in compatible_contracts(current)[1:]


def test_retired_region_floor_is_ignored_by_body_collection_and_body_anchors():
    from stash_ai.recognition.body_collection import quality
    from stash_ai.recognition.config import defaults
    from stash_ai.recognition.person_anchor import anchor_gate
    settings = dict(min_person_pixels=1, min_keypoints=0, min_sharpness=0, max_overlap=1.,
                    sharpness_mode='detail', min_regional_sharpness=100., max_edge_width_px=0.)
    gray = texture(120,73).clip(0,255).astype(np.uint8)
    person = dict(bounds=[0,0,73,120], keypoints=joint_locations(), mask_usage={'sharpness':False})
    with Image.fromarray(gray) as image:
        q, reason = quality(image, person, [person], settings)
    assert reason is None and 'regional_sharpness' not in q
    q.update(regional_sharpness=.1, regional_sharpness_regions=2)  # Previous scan evidence.
    identity = defaults()['sapiensid']['identities']
    identity.update(anchor_sharpness_mode='detail', anchor_min_regional_sharpness=100.,
                    anchor_min_keypoints=0, anchor_min_sharpness=0., anchor_min_person_pixels=None)
    evidence = dict(quality=q, person=person)
    assert anchor_gate(evidence, identity)['eligible']

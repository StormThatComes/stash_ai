"""Directional reblur must use independent foreground evidence and survive retry/replay."""
import json
import sqlite3

import cv2
import numpy as np
import pytest
import torch

from stash_ai.recognition.admission_report import sharpness_checks
from stash_ai.recognition.blur_quality import batch, measure, records
from stash_ai.recognition.pose_policy import compact_quality
from stash_ai.recognition.sharpness_details import comparison, describe
from stash_ai.recognition.sharpness_gates import directional_score, failure, sql
from stash_ai.recognition.sharpness_recovery import METHOD as RETRY_METHOD


def texture():
    noise = np.random.default_rng(42).normal(size=(112, 112)).astype(np.float32)
    smooth = cv2.GaussianBlur(noise, (0, 0), 1.2)
    return np.clip(127 + 42*smooth/smooth.std(), 0, 255)


@pytest.mark.parametrize('size', [112, 384])
def test_constant_gradient_has_tiles_but_no_directional_loss(size):
    # The gradient survives reblurring unchanged. It has ample energy and
    # support, so the former tile-count check alone admitted a clipped zero.
    pixels = np.minimum(2 * np.arange(size, dtype=np.float32), 255)
    ramp = np.tile(pixels, (size, 1))
    tensor = torch.from_numpy(ramp[None])
    device, = records(batch(tensor, torch.ones_like(tensor, dtype=torch.bool), torch).tolist(), diagnostics=True)
    for q in (measure(ramp), device):
        assert q['directional_sharpness_tiles'] >= 2
        assert q['directional_sharpness'] is q['directional_sharpness_angle'] is None
        assert any('no measurable energy loss' in line for line in describe(q))
        settings = dict(sharpness_mode='detail', min_directional_sharpness=8)
        assert failure(q, dict(settings, measure_kim_blur=True)) is None
        assert failure(q, dict(settings, measure_kim_blur=False)) == 'detail_evidence_missing'


@pytest.mark.parametrize('score,display', [(0., 'unavailable'), (.0001, '0.0001')])
def test_inspect_and_tuner_distinguish_zero_from_small_measurements(score, display):
    from stash_ai.recognition.sharpness_details import value
    from stash_ai.recognition.tune_sharpness import caption
    q = dict(directional_sharpness=score, directional_sharpness_angle=0, directional_sharpness_tiles=3)
    settings = dict(sharpness_mode='detail', min_directional_sharpness=8, measure_kim_blur=True)
    row = sharpness_checks(q, settings, 'detection.')[-1]
    assert row['status'] == ('fail' if score else 'disabled')
    assert ('comparison skipped' in comparison(row)) is (score == 0)
    assert value(q, 'directional_sharpness') == display
    assert f'directional {display} |' in caption([dict(label='F0', region='ellipse', quality=q, failed=failure(q, settings))])


@pytest.mark.parametrize('mode,floor,active', [
    ('legacy', 8, False), ('detail', 0, False), ('detail', 8, True), ('split_with_retry', 8, True)])
def test_refresh_only_decisions_using_directional_detail(monkeypatch, mode, floor, active):
    from types import SimpleNamespace
    from stash_ai.recognition import scanning
    from stash_ai.recognition.clustering import _detail_admission
    from stash_ai.recognition.config import defaults
    from stash_ai.recognition.portraits import _policy_value
    data = defaults()
    data['detection'].update(sharpness_mode=mode, min_directional_sharpness=floor)
    data['clustering'].update(auxiliary_sharpness_mode=mode, auxiliary_min_directional_sharpness=floor)
    data['portraits']['anchor_only'] = True
    config = SimpleNamespace(data=data)
    monkeypatch.setattr(scanning, 'digest', lambda payload: payload)
    assert (scanning.scan_identity(config, 'ns')['quality_format'] == 24) is active
    assert (_detail_admission(data).get('detail_admission') == 5) is active
    assert (_policy_value(config)['version'] == 17) is active


@pytest.mark.parametrize('kim', [True, False])
def test_previous_body_zero_policy_only_supplies_frozen_rivals(kim):
    from types import SimpleNamespace
    from stash_ai.recognition import body_observations, person_signal
    from stash_ai.recognition.config import defaults
    config = SimpleNamespace(data=defaults())
    collection = config.data['sapiensid']['collection']
    collection.update(sharpness_mode='detail', measure_kim_blur=kim, min_directional_sharpness=8)
    current, *historical = body_observations.compatible_contracts(config)
    assert current == body_observations.contract(config)
    assert body_observations.contract(config, previous_directional_admission=True) in historical
    assert person_signal.contract(config) != person_signal.contract(config, previous_directional_admission=True)
    collection['min_directional_sharpness'] = 0
    assert body_observations.contract(config) == body_observations.contract(config, previous_directional_admission=True)


@pytest.mark.parametrize('angle,x,y', [(0, 1, 0), (45, 1, 1), (90, 0, 1), (135, -1, 1)])
def test_oriented_smear_keeps_isotropic_detail_but_fails_in_the_measured_direction(angle, x, y):
    pixels = texture()
    kernel = np.zeros((21, 21), np.float32)
    offsets = np.arange(-10, 11)
    kernel[10+y*offsets, 10+x*offsets] = np.exp(-.5*(offsets/4)**2)
    smeared = cv2.filter2D(pixels, -1, kernel/kernel.sum())
    q = measure(smeared)
    settings = dict(sharpness_mode='detail', min_sharpness=35, min_directional_sharpness=20)
    assert failure(measure(pixels), settings) is None
    assert q['detail_sharpness'] > 35 and failure(q, settings) == 'directional_sharpness'
    assert q['directional_sharpness_angle'] == angle and q['directional_sharpness_tiles'] >= 2
    tensor = torch.from_numpy(smeared[None])
    device, = records(batch(tensor, torch.ones_like(tensor, dtype=torch.bool), torch).tolist(), diagnostics=True)
    for field in ('directional_sharpness', 'directional_sharpness_angle', 'directional_sharpness_tiles'):
        assert device[field] == pytest.approx(q[field], abs=1e-4)


def test_two_tiles_must_both_support_rejection_and_excluded_pixels_have_no_vote():
    # Keep exactly one interior 32px tile per island with its 7px filter margin.
    image = texture()
    image[64:110, 64:110] = image[:46, :46]
    blurred = cv2.GaussianBlur(image, (0, 0), 3)
    mask = np.zeros(image.shape, bool)
    for i in (0, 64):
        mask[i:i+46, i:i+46] = True
    sharp = measure(image, mask)['directional_sharpness']
    image[:46, :46] = blurred[:46, :46]
    both = measure(image, mask)
    assert both['directional_sharpness_tiles'] == 2
    assert both['directional_sharpness'] == pytest.approx(sharp, abs=1e-4)
    assert measure(blurred, mask)['directional_sharpness'] < sharp - 10
    image[~mask] = 255
    assert measure(image, mask)['directional_sharpness'] == both['directional_sharpness']
    mask[:46, :46] = False
    assert measure(image, mask)['directional_sharpness'] is None


@pytest.mark.parametrize('mode', ['legacy', 'detail', 'split', 'split_with_retry'])
def test_directional_floor_matches_inspect_sql_and_compact_replay(mode):
    settings = dict(sharpness_mode=mode, min_directional_sharpness=8., min_sharpness=4.,
                    min_motion_sharpness=60., min_focus_sharpness=40.)
    retry = dict(method=RETRY_METHOD, reason='estimated', fit_residual=.1, focus_sharpness=42., motion_sharpness=67.,
                 edge_counts=[10]*4, tile_counts=[3]*4)
    q = dict(sharpness=30., detail_sharpness=37., sharpness_split_reason='insufficient_edge_support',
             face_edge_retry=retry, directional_sharpness_angle=0, directional_sharpness_tiles=6)
    with sqlite3.connect(':memory:') as db:
        for patch in ({}, {'directional_sharpness': 0.}, {'directional_sharpness': 8.}, {'directional_sharpness': 7.99},
                      {'directional_sharpness': 2., 'directional_sharpness_tiles': 1},
                      {'directional_sharpness': 5., 'directional_sharpness_angle': True}):
            sample = dict(q, **patch)
            if patch == {'directional_sharpness': 0.}:
                assert directional_score(sample) is None
            below_floor = patch == {'directional_sharpness': 7.99} and mode in ('detail', 'split_with_retry')
            blocked = below_floor or (mode == 'detail' and directional_score(sample) is None)
            raw = json.dumps(sample)
            for record in (raw, compact_quality(raw)):
                assert (failure(json.loads(record), settings) is not None) is blocked
                passed, = db.execute('SELECT '+sql('o', settings)+' FROM (SELECT ? AS quality) o', (record,)).fetchone()
                assert bool(passed) is not blocked
            checks = sharpness_checks(sample, settings, 'detection.')
            assert any(r['status']=='fail' for r in checks) is blocked
            if below_floor:
                assert '0°' in comparison(checks[-1]) and '7.99 < 8' in comparison(checks[-1])
                assert failure(sample, dict(settings, min_directional_sharpness=0.)) is None
            if mode == 'split_with_retry':
                assert checks[0]['sharpness_source'] == 'split_retry'
                assert checks[-1]['sharpness_source'] == 'directional_detail'
                if not patch:
                    assert 'comparison skipped' in comparison(checks[-1])


@pytest.mark.parametrize('quality,source', [
    ({'sharpness_confidence': .8, 'focus_sharpness': 50., 'motion_sharpness': 80.}, 'split_primary'),
    ({'sharpness_split_reason': 'insufficient_edge_support'}, 'legacy_fallback'),
])
def test_primary_and_legacy_fallback_in_retry_mode_still_check_direction(quality, source):
    sample = dict(quality, sharpness=20., face_profile=True, directional_sharpness=4.,
                  directional_sharpness_angle=45, directional_sharpness_tiles=2)
    settings = dict(sharpness_mode='split_with_retry', min_sharpness=5., min_focus_sharpness=40.,
                    min_motion_sharpness=60., min_directional_sharpness=8.)
    assert failure(sample, settings) == 'directional_sharpness'
    rows = sharpness_checks(sample, settings, 'detection.')
    assert (rows[0]['sharpness_source'], rows[0]['status']) == (source, 'pass')
    assert (rows[-1]['sharpness_source'], rows[-1]['status']) == ('directional_detail', 'fail')
    with sqlite3.connect(':memory:') as db:
        passed, = db.execute('SELECT '+sql('o', settings)+' FROM (SELECT ? AS quality) o',
                             (compact_quality(json.dumps(sample)),)).fetchone()
        assert not passed

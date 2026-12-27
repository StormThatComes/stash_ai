"""Globally assigned, partially overlapping RF masks with copied raw poses."""
from types import SimpleNamespace
import numpy as np
from PIL import Image
import pytest

from stash_ai.recognition import pose_refinement_config as rules
from stash_ai.recognition.body_observations import compatible_contracts, contract
from stash_ai.recognition.config import defaults
from tests.test_recognition_rf_workflow import pipeline, prediction, pose_points, mask


def contact(overlap=10, *, fail=False, copied=True, reverse=False, **settings):
    a, b = mask(20, 60+overlap), mask(60, 110)
    boxes = [[20, 10, 70, 90], [60, 10, 110, 90]]
    if reverse:
        boxes.reverse()
    seen = []

    def predict(frames):
        result = []
        for image, (box,) in frames:
            isolated = image.getpixel((0, 0)) == (255,)*3
            if isolated:
                assert image.getpixel((65, 50)) == (255,)*3
                seen.append(box[0])
            shift = 54 if box[0] == 60 and (not copied or isolated and not fail) else 0
            points = pose_points() + [shift, 0]
            if not isolated and copied:
                points[[5, 6, 11, 12], 0] = 63
            result.append(prediction(points))
        return result

    flow = pipeline([(31, a, .99), (44, b, .65)], SimpleNamespace(batch_size=2, predict_many=predict),
                    mode='all', rf_rotation='off', min_prompt_points=1, **settings)
    with Image.new('RGB', (160, 100)) as image:
        rows = flow.predict(image, boxes)[3]
    return (rows[::-1] if reverse else rows), seen


@pytest.mark.parametrize('reverse', [False, True])
def test_pair_needs_two_measured_poses_without_shared_pixels(reverse):
    rows, seen = contact(reverse=reverse)
    assert sorted(seen) == [20, 60]
    assert all(r.get('mask_valid') for r in rows)
    assert [r['mask_instance'] for r in rows] == [31, 44]
    assert [r['rf_peers'] for r in rows] == [[44], [31]]
    assert all(r['rf_pose']['contact_split'] == 'exclusive_pose' for r in rows)


@pytest.mark.parametrize('options', [dict(overlap=23), dict(copied=False), dict(rf_local_retry=False),
                                     dict(rf_soft_masks=False),dict(max_retry_jobs_per_cue=1)])
def test_shared_foreground_or_insufficient_budget_cannot_force_pair(options):
    rows, seen = contact(**options)
    assert not seen
    assert not any(r['rf_pose'].get('contact_split') for r in rows)


def test_failed_second_pose_does_not_replace_first():
    rows, seen = contact(fail=True)
    assert seen == [20, 60]
    assert not any(r['rf_pose'].get('contact_split') for r in rows)


def test_legacy_pair_is_only_a_rival():
    cfg = SimpleNamespace(data=defaults())
    pose = cfg.data['sapiensid']['pose']
    pose.update(backend='pmpose', detector='rfdetr_xl')
    pose['refinement'].update(enabled=True, backend='rfdetr_seg_large', rf_mask_first=True, mode='all')
    with rules.previous_frame_ownership(4):
        prior = contract(cfg)
    assert prior != contract(cfg)
    assert prior in compatible_contracts(cfg)[1:]

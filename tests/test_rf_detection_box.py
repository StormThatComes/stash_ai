"""Restrict a connected RF leak before admission, without changing shared proposals."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from stash_ai.recognition.config import load
from stash_ai.recognition.mask_candidates import check_mask
from stash_ai.recognition.pose_refinement_config import defaults, contract
from stash_ai.recognition.tune_editor import Settings, parameter_help
from stash_ai.recognition.tune_mask_candidate import preview, record
from tests.test_recognition_rf_workflow import BOX, pipeline, mask


def policy(**changes):
    settings = dict(defaults(), backend='rfdetr_seg_large', rf_mask_first=True, rf_clip_to_detection_box=True)
    return dict(settings, **changes)


def test_clip_before_foreign_checks_and_expansion_on_connected_mask():
    raw = mask(20, 120)
    def assess(**opts):
        return check_mask(raw, .95, np.array([[30, 30]]), np.array([[90, 50]]),
                          BOX, policy(**opts), (160, 100))

    clipped, box, failure = assess()
    assert failure is None and box == BOX
    np.testing.assert_array_equal(clipped, mask())
    assert assess(rf_clip_to_detection_box=False)[2] == 'foreign_core_in_mask'
    assert assess(backend='sam_pose2seg', rf_mask_first=False)[2] == 'foreign_core_in_mask'
    padded, box, failure = assess(rf_detection_box_padding=.1)
    assert failure is None and box == [20, 10, 64, 90]
    np.testing.assert_array_equal(padded, mask(20, 64))
    np.testing.assert_array_equal(raw, mask(20, 120))


def test_detector_limit_used_for_final_mask_and_live_preview():
    model = pipeline([(31, mask(20, 120), .96)], rf_clip_to_detection_box=True, rf_local_retry=False)
    history = SimpleNamespace(samples=[], bytes=0)
    with Image.new('RGB', (160, 100)) as image:
        row = model.predict(image, [BOX])[3][0]
        assert row['mask_pixels'] == int(mask().sum())
        sample = record(history, mask(20, 120), .96, 'P0', BOX, [[30, 30]], [], [], [], (0, 1))
        canvas, status, _, clean = preview(image, sample, model.settings, 'Removed pixels')
        canvas.close()
        assert '4800 pixels removed' in status
        np.testing.assert_array_equal(clean, mask())


def test_detection_editor_and_inactive_mask_contract():
    editor = Settings(load(Path(__file__).resolve().parents[1] / 'facial_recognition.yml'))
    path = 'pose.mask.rf_detection_box_padding'
    assert 'Live mask' in parameter_help(path, editor)
    editor.edit('pose.mask.rf_clip_to_detection_box', 'true')
    editor.edit(path, '0.05')
    settings = editor.effective().data['sapiensid']['pose']['refinement']
    assert settings['rf_clip_to_detection_box'] and settings['rf_detection_box_padding'] == .05
    with pytest.raises(ValueError):
        editor.edit(path, '-0.1')
    off = policy(rf_clip_to_detection_box=False)
    assert contract(off) == contract(dict(off, rf_detection_box_padding=.1))
    assert contract(off) != contract(policy())

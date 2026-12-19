"""Use actual RF workflow, controlled segmentation labels and deterministic SAM responses."""
import json
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from stash_ai.recognition import rf_contact_parts as parts
from stash_ai.recognition.rf_contact_candidates import decode, protection
from tests.test_recognition_pose_refinement import pose_points
from tests.test_rf_negative_mask import BOTH, workflow, predict, mask


def labels():
    a = np.zeros_like(BOTH[1], dtype=np.uint8)
    a[79:89, 25:35] = 5
    a[79:89, 40:50] = 14
    a[79:89, 77:87] = 9
    return a


def model(**changes):
    settings = dict(rf_contact_parts=True, rf_contact_parts_candidates=True)
    s = workflow(**dict(settings, **changes))
    s.contact_parts = SimpleNamespace(predict=lambda image: labels())
    return s


def test_single_rf_query_gets_an_actual_new_proposal_and_replays_without_parts():
    w = model()
    row, = predict(w, [])
    assert row['mask_valid'] and row['mask_pixels'] == int(mask().sum())
    assert row['rf_negative']['source'] == 'parts'
    assert row['rf_contact_candidates'][0]['result'] == 'applied'
    assert row['retry_budget']['used'] == dict(rf_contact_parts=1, rf_contact_parts_candidate=1)
    assert len(w.sam.calls) == 1
    w.contact_parts = None
    saved = json.loads(json.dumps({k: row[k] for k in ('rf_pose', 'rf_negative', 'mask_instance')}))
    with Image.new('RGB', (160, 100)) as im, w.mask_frame(im) as replay:
        np.testing.assert_array_equal(replay.predict_record(saved, [], [])[0], mask())
        w.sam.left[42, 63] = True
        assert replay.predict_record(saved, [], []) is None
        assert w.contact_parts is None


@pytest.mark.parametrize('changes', [dict(rf_contact_parts_candidates=False), dict(rf_negative_enabled=False),
                                    dict(rf_contact_parts=False), dict(max_retry_jobs_per_cue=1),
                                    dict(rf_negative_mode='rejected')])
def test_opt_in_and_budget(changes):
    w = model(**changes)
    row, = predict(w, [])
    assert not w.sam.calls and 'rf_negative' not in row
    assert row['mask_pixels'] == BOTH[1].sum()


def test_low_score_or_sam_ambiguity_keeps_the_ordinary_negative_mask_path():
    for value, expected in ((.1, 'low_sam_score'), (.99, 'ambiguous_ownership')):
        w = model()
        w.sam.scores[0] = value
        w.sam.left = BOTH[1]
        row, = predict(w)
        assert row['rf_contact_candidates'][0]['result'] == expected
        assert row['rf_negative_check']['source'] == 'unassigned_face'
        assert 'rf_negative' not in row and len(w.sam.calls) == 3


def test_matching_requires_two_distinct_supported_ankles_and_handles_scaled_maps():
    a, xy = labels(), pose_points()
    valid = np.ones(17, bool)
    full = BOTH[1].repeat(2, 0).repeat(2, 1)
    rival, = parts.prompts(full, a, xy*2, valid, 8)
    assert 154 <= rival[0] <= 174
    valid[15] = False
    assert not len(parts.prompts(full, a, xy*2, valid, 8))
    valid[15] = True
    xy[16] = xy[15]
    assert not len(parts.prompts(full, a, xy*2, valid, 8))
    a[12:22, 30:40] = a[12:22, 65:75] = 3
    face, = parts.prompts(full, a, xy*2, valid, 8)
    assert 130 <= face[0] <= 150


def test_unprompted_differences_and_supported_limbs_are_preserved():
    raw = BOTH[1].copy()
    keep = mask()
    keep[42:45, 37:42] = False
    keep[38:50, 49:60] = False
    w = model(rf_negative_max_removed_fraction=.6)
    w.sam.left = keep
    xy = pose_points()
    report = dict(own=xy[[0, 5, 6]].tolist(), rival=[[80, 80]], guard=protection(xy, np.ones(17, bool), 5))
    with Image.new('RGB', (160, 100)) as image:
        assert decode(w, image, raw, report) is None
        assert report['result'] == 'unsafe_area'
        # A smaller local difference may use the supported arm as a guard.
        keep[:, 60:79] = raw[:, 60:79]
        keep[38:50, 60:79] = False
        keep[:60, 79:] = raw[:60, 79:]
        keep[38:50, 79:] = False
        result = decode(w, image, raw, report)
    assert result[43, 40] and result[44, 51] and not result[80, 80]
    np.testing.assert_array_equal(raw, BOTH[1])

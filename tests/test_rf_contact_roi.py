import numpy as np
import pytest
from stash_ai.recognition import rf_workflow
from stash_ai.recognition.rf_instances import Proposal
from stash_ai.recognition.rf_contact_roi import extract_view
from tests.test_rf_seg_rotation import frame
from tests.test_recognition_rf_workflow import pipeline


@pytest.mark.parametrize('angle', [90, 180, 270])
def test_local_segments_replay_with_offset_and_soft_mask(monkeypatch, angle):
    roi = [8, 10, 98, 78]
    expected = np.zeros((100, 160), bool)
    expected[25:64, 18:52] = 1
    def extract(workflow, image, region):
        assert region is None
        mask = np.rot90(expected[10:78, 8:98], angle//90)
        assert image.size == mask.shape[::-1]
        return [Proposal(42, mask, .91, mask.astype(np.uint8)*241)]
    monkeypatch.setattr(rf_workflow, 'extract', extract)
    wf = pipeline(rf_contact_recovery=True, rf_contact_roi_retry=True)
    with frame() as image:
        p, = extract_view(wf, image, roi, angle)
        np.testing.assert_array_equal(p.probability, expected*241)
        with wf.mask_frame(image) as replay:
            actual, score = replay.predict_record(dict(rf_pose={}, rf_contact_roi=roi,
                rf_seg_angle=angle, mask_instance=42), [], [])
            assert score == .91
            np.testing.assert_array_equal(actual, expected)


def test_local_search_reserves_two_jobs(monkeypatch):
    from stash_ai.recognition.rf_contact_roi import search
    from stash_ai.recognition.rf_workflow import Frame
    from tests.test_rf_pair_recovery import WIDE
    from tests.test_recognition_rf_workflow import mask
    wf = pipeline(max_retry_jobs_per_cue=3)
    calls = []
    monkeypatch.setattr(rf_workflow, 'extract', lambda w, im, roi: calls.append(roi) or [])
    with frame() as image:
        state = Frame(wf, image, [WIDE])
        owner = {'rf_pose': {'contact_signals': ['extra_leg_bands']}}
        report = {}
        assert not list(search(state, owner, [Proposal(7, mask(), .9)], report))
        assert report['limited'] and len(calls) == 1

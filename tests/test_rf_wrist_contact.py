"""One person's wrist and another person's ankle coincide at the mask boundary."""
import numpy as np
from PIL import Image
import pytest

from stash_ai.recognition import rf_instances as rf, rf_contact_roi
from stash_ai.recognition.rf_selection import finish
from stash_ai.recognition.rf_workflow import Frame
from tests.test_recognition_rf_workflow import pipeline, prediction, pose_points, mask


def exercise(monkeypatch, reverse=False, change=None):
    wf = pipeline(mode='all', recover_prompt_points=True, rf_rotation='adaptive', max_prompt_points=8,
                  min_prompt_points=1, max_foreign_coverage=.05,
                  max_retry_jobs_per_cue=0 if change == 'budget' else 16)
    a, b = mask(20, 60), mask(60, 112)
    first, second = pose_points(), pose_points() + [52, 0]
    second[5] = [54, 35]
    second[7] = [68, 61]
    second[9] = [56, 65]
    first[15] = [53, 65]
    boxes = [[20, 10, 78, 90], [48, 10, 112, 90]]
    if change == 'no_knee':
        first[13] = -1
    if reverse:
        boxes.reverse()
    xy, scores, meta = prediction([second, first] if reverse else [first, second])
    scores[int(not reverse), 9] = 0 if change == 'missing' else .41
    original = scores.copy()
    calls = []

    def crop(workflow, image, roi, angle):
        calls.append((roi, angle))
        u, v = a.copy(), b.copy()
        u[60:70, 50:60], v[60:70, 50:60] = False, True
        if change == 'torso':
            u[57:63, 41:47] = False
        if change == 'stays':
            u[65, 53], v[65, 53] = True, False
        if change == 'disconnected':
            u[60:70, 54], v[60:70, 54] = True, False
        if change == 'large':
            u[10:30, :] = False
        return [rf.Proposal(0, v, .88 if change == 'weaker' else .96), rf.Proposal(8, u, .97)]

    monkeypatch.setattr(rf_contact_roi, 'extract_view', crop)
    with Image.new('RGB', (160, 100)) as im:
        state = im._rf_state = Frame(wf, im, boxes)
        state.initial_pool = [rf.Proposal(0, a, .9), rf.Proposal(1, b, .9)]
        state.prepare({})
        for i in range(2):
            state.trace[i].update(query=state.matches[i].query, angle=0 if change == 'angle' else 90)
        result = finish(state, wf.refined, im, boxes, (xy, scores, meta))
        assert im._rf_state is state
        np.testing.assert_array_equal(original, scores)
        assert not result[1][int(not reverse), 5]
        records = result[3][::-1] if reverse else result[3]
        assert all(r.get('mask_valid') for r in records)
        if change:
            assert [r['mask_instance'] for r in records] == [0, 1]
            assert not any('rf_contact_roi' in r for r in records)
            assert result[1][int(reverse), 15] > 0
            return calls
        assert [r['mask_instance'] for r in records] == [8, 0]
        assert calls == [(records[0]['rf_contact_roi'], 90)]
        assert result[1][int(reverse), 15] == 0
        assert result[1][int(not reverse), 9] <= .41
        with wf.mask_frame(im) as replay:
            left, right = [replay.predict_record(r, [], [])[0] for r in records]
            assert not left[65, 55] and right[65, 55]
        assert len(calls) == 2


@pytest.mark.parametrize('reverse', [False, True])
def test_local_pair_preserves_the_torsos_and_removes_the_disputed_endpoint(monkeypatch, reverse):
    exercise(monkeypatch, reverse)


@pytest.mark.parametrize('change', ['angle', 'no_knee', 'budget', 'weaker', 'torso', 'large', 'stays', 'missing', 'disconnected'])
def test_inconclusive_retry_keeps_both_original_masks(monkeypatch, change):
    calls = exercise(monkeypatch, change=change)
    assert len(calls) == int(change not in ('angle', 'no_knee', 'budget', 'missing'))


def test_replay_never_promotes_previous_wrist_decisions():
    from types import SimpleNamespace
    from stash_ai.recognition import pose_refinement_config as rules
    from stash_ai.recognition.body_observations import compatible_contracts, contract
    from stash_ai.recognition.config import defaults

    cfg = SimpleNamespace(data=defaults())
    pose = cfg.data['sapiensid']['pose']
    pose.update(backend='pmpose', detector='rfdetr_xl')
    s = pose['refinement']
    s.update(enabled=True, backend='rfdetr_seg_large', rf_mask_first=True,
             recover_prompt_points=True, mode='all', rf_rotation='adaptive', pose_second_pass=False)
    with rules.previous_frame_ownership(13):
        prior = contract(cfg)
    assert prior != contract(cfg) and prior in compatible_contracts(cfg)[1:]
    s['rf_rotation'] = 'off'
    with rules.previous_frame_ownership(13):
        disabled = contract(cfg)
    # Isolate v14's wrist change from v15's rotation-independent collision checks.
    with rules.previous_frame_ownership(14):
        assert disabled == contract(cfg)
    assert disabled in compatible_contracts(cfg)[1:]


def test_crop_diagnostics_do_not_serialize_raw_masks():
    from stash_ai.recognition.fragmentation_records import quality_record
    from stash_ai.recognition.rf_mask_lifecycle import trace
    details = dict(rf_pose=dict(wrist_crop_angle=270, withheld_ankle=16))
    stored = quality_record(dict(rf_quality=trace(details, object(), None)))['rf_quality']
    assert stored['wrist_crop_angle'] == 270 and stored['withheld_ankle'] == 16

"""Partial COCO poses can prompt subtraction without certifying a full torso."""
import json

import numpy as np
from PIL import Image
import pytest

from stash_ai.recognition.detection_phases import capture
from stash_ai.recognition.fragmentation_records import negative_mask
from tests.test_recognition_pose_refinement import Pose
from tests.test_rf_negative_mask import BOTH, WIDE, mask, predict, workflow


RIGHT = [60, 10, 100, 90]
LEFT_LEG = (11, 13, 15)


class Occluded(Pose):
    def __init__(self, visible, edit=None):
        super().__init__()
        self.visible = visible
        self.edit = edit

    def predict_many(self, frames):
        rows = super().predict_many(frames)
        for (_, boxes), (xy, scores, quality) in zip(frames, rows):
            quality['flip_agreement'] = np.ones_like(scores)
            for i, box in enumerate(boxes):
                if box[0] not in self.visible:
                    continue
                missing = sorted(set(range(17)) - set(self.visible[box[0]]))
                scores[i, missing] = 0
                if self.edit:
                    self.edit(xy[i], scores[i], quality)
        return rows


@pytest.mark.parametrize('visible, side', [
    ({20: LEFT_LEG}, 'target'),
    ({60: LEFT_LEG}, 'rival'),
    ({20: LEFT_LEG, 60: (12, 14, 16)}, 'both'),
    ({20: (11, 13)}, 'target'),
    ({60: (12, 14)}, 'rival'),
    ({20: (13, 14, 15, 16)}, 'target'),
    ({60: (5, 7, 9)}, 'rival'),
])
@pytest.mark.parametrize('recover, minimum', [(True, 1), (False, 2)])
def test_partial_pose_corrects_merged_rf_proposal(visible, side, recover, minimum):
    model = workflow(pose=Occluded(visible), recover_prompt_points=recover, min_prompt_points=minimum)
    with Image.new('RGB', (160, 100)) as image, capture(image, backend='pmpose') as history:
        row = model.predict(image, [WIDE, RIGHT])[3][0]
        assert row['mask_valid'] and row['mask_pixels'] == mask().sum()
        assert row['rf_negative']['source'] == 'peer_keypoints'
        assert row['rf_negative']['limb_support'] == side
        assert 'rf_seed' not in row and not row['separated']
        assert row['retry_budget']['used']['rf_negative_mask'] == 2
        assert model.sam.encodings == 1 and len(model.sam.calls) == 2
        assert any('limb prompts=' + side in p.note for phase in history.phases for p in phase.people)
        report = negative_mask(dict(pose_refinement=row))
        assert report['limb_support'] == side and 'own' not in report and 'rival' not in report
        saved = json.loads(json.dumps(row))
        with model.mask_frame(image) as replay:
            pixels, _ = replay.predict_record(saved, [], [])
            np.testing.assert_array_equal(pixels, mask())


def test_independent_instance_with_occluded_target_and_no_peer_pose():
    model = workflow([BOTH, (11, mask(65, 98), .92)], pose=Occluded({20: LEFT_LEG}))
    row, = predict(model, [])
    assert row['rf_negative']['source'] == 'unassigned_instance'
    assert row['mask_pixels'] == mask().sum()
    assert row['rf_limb_prompts'] == list(LEFT_LEG)


def test_two_hips_keep_existing_prompt_choice_even_with_visible_legs():
    model = workflow(pose=Occluded({20: range(11, 17), 60: range(11, 17)}))
    row = predict(model, [], [WIDE, RIGHT])[0]
    assert 'limb_support' not in row['rf_negative']
    assert row['rf_negative']['own'] == [[30, 60], [45, 60]]
    assert row['rf_negative']['rival'] == [[70, 60], [85, 60]]


@pytest.mark.parametrize('keep', [(11,), (11, 14), (11, 15), (13, 15), (7, 9)])
def test_one_point_or_unrelated_endpoints_cannot_prompt_a_cut(keep):
    model = workflow(pose=Occluded({60: keep}), min_prompt_points=1)
    predict(model, [], [WIDE, RIGHT])
    assert not model.sam.calls


@pytest.mark.parametrize('gate', ['visibility', 'presence', 'score', 'flip', 'crop', 'copied', 'collapsed'])
def test_measurement_gates_and_peer_clearance_apply_to_the_entire_segment(gate):
    def edit(xy, scores, quality):
        if gate == 'score':
            scores[13] = .2
        elif gate == 'flip':
            quality['flip_agreement'][0, 13] = 0
        elif gate == 'crop':
            xy[13] = [100, 75]
        elif gate == 'copied':
            xy[13] = [45, 75]
        elif gate == 'collapsed':
            xy[13] = xy[11]
        else:
            quality[gate][0, 13] = .1

    # Overlap the two boxes so the copied joint is inside both crops.
    model = workflow(pose=Occluded({40: LEFT_LEG}, edit), min_prompt_points=1)
    predict(model, [], [WIDE, [40, 10, 100, 90]])
    assert not model.sam.calls


def test_limb_must_cross_foreground_and_have_an_independent_rival():
    disconnected = mask(20, 100)
    disconnected[63:73, 67:74] = False
    model = workflow([(10, disconnected, .99)], pose=Occluded({60: LEFT_LEG}))
    predict(model, [], [WIDE, RIGHT])
    assert not model.sam.calls
    model = workflow(pose=Occluded({20: LEFT_LEG}))
    row, = predict(model, [])
    assert row['mask_valid'] and not model.sam.calls


def test_admission_switches_and_budget_survive_partial_pose_support():
    for settings in (dict(rf_negative_enabled=False), dict(rf_negative_use_peer_keypoints=False),
                     dict(max_retry_jobs_per_cue=1)):
        model = workflow(pose=Occluded({60: LEFT_LEG}), **settings)
        predict(model, [], [WIDE, RIGHT])
        assert not model.sam.calls


def test_contact_hip_can_confirm_but_never_prompt_a_distinct_lower_leg():
    def touching(xy, scores, quality):
        xy[11] = [45, 60]
        xy[13] = [70, 72]
        xy[15] = [74, 85]

    model = workflow(pose=Occluded({40: LEFT_LEG}, touching), min_prompt_points=1)
    predict(model, [], [WIDE, [40, 10, 100, 90]])
    assert model.sam.calls[0][1].tolist() == [[70, 72], [74, 85]]


def test_inverted_leg_with_rf_reranking_and_initial_limb_prompts():
    def inverted(xy, scores, quality):
        xy[:, 1] = 100 - xy[:, 1]

    model = workflow(pose=Occluded({60: LEFT_LEG}, inverted), recover_prompt_points=True,
                     rf_rerank_candidates=True, negative_limb_prompts=True, min_prompt_points=1)
    row = predict(model, [], [WIDE, RIGHT])[0]
    assert row['rf_negative']['limb_support'] == 'rival'
    assert row['mask_pixels'] == mask().sum()


def test_duplicate_lower_legs_do_not_establish_two_independent_segments():
    def duplicate(xy, scores, quality):
        xy[[14, 16]] = xy[[13, 15]]

    model = workflow(pose=Occluded({60: (13, 14, 15, 16)}, duplicate), min_prompt_points=1)
    predict(model, [], [WIDE, RIGHT])
    assert not model.sam.calls


def test_limb_support_does_not_override_explicit_prompt_minimum():
    model = workflow(pose=Occluded({20: (11, 13)}), min_prompt_points=3, max_prompt_points=3)
    row = predict(model, [], [WIDE, RIGHT])[0]
    assert 'rf_limb_prompts' not in row and not model.sam.calls


def test_unassigned_face_alone_is_ambiguous_without_a_target_head():
    model = workflow(pose=Occluded({20: LEFT_LEG}))
    row, = predict(model)
    assert row['mask_valid'] and not model.sam.calls

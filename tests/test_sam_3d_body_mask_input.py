"""SAM 3D Body mask inputs without a GPU or gated weights."""
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest
import torch

from stash_ai.recognition import detection_phases, rf_contact_mesh as mesh, rf_mesh_masks as inputs
from stash_ai.recognition.pose_refinement_config import contract
from stash_ai.recognition.refinement_budget import budget
from stash_ai.recognition.rf_instances import Proposal
from tests.test_recognition_pose_refinement import pose_points
from tests.test_rf_contact_mesh import example
from tests.test_rf_mesh_prompts import pipeline
from tests.test_rf_negative_mask import BOTH, WIDE, mask, predict


def test_only_active_sam_body_conditioning_changes_identity():
    for flags in ({'rf_contact_mesh': False}, {'rf_contact_mesh_anny': True}, {'rf_mask_first': False}, {}):
        settings = pipeline(**flags)[0].settings
        a, b = contract(settings), contract(dict(settings, rf_contact_mesh_mask_conditioning=True))
        assert (a == b) == bool(flags)


def test_single_candidate_uses_rf_input_without_another_decode():
    w, _ = pipeline(rf_contact_mesh_mask_conditioning=True)
    calls = []
    w.contact_mesh.predict = lambda image, boxes, *, masks: calls.append(masks) or [mask()]
    row, = predict(w)
    assert row['rf_mesh_generation']['mesh_conditioning'] == 'rf'
    assert '3D input=RF masks' in detection_phases._contact_details(row)
    assert row['rf_negative']['source'] == 'mesh'
    assert row['retry_budget']['used'] == {'rf_contact_mesh': 1, 'rf_contact_mesh_candidate': 1}
    packed, = calls
    assert packed.dtype == np.uint8 and packed.flags.c_contiguous
    np.testing.assert_array_equal(packed, [BOTH[1]])


def test_pose_order_clipping_exclusive_pixels_and_leg_only_support():
    left, right = mask(5, 65), mask(55, 125)
    state = SimpleNamespace(settings={'rf_contact_mesh_mask_conditioning': True},
                            indices=[3, 0], matches={3: Proposal(11, left, .8), 0: Proposal(4, right, .9)})
    ordered = inputs.for_people(state, 1, right, [1, 0])
    legs = np.arange(17) >= 11
    poses = [(pose_points() + [40, 0], legs), (pose_points(), legs)]
    planes, reason = inputs.prepare((160, 100), [WIDE, WIDE], ordered, poses)
    assert reason == 'rf'
    np.testing.assert_array_equal(planes, [mask(65, 100), mask(20, 55)])
    np.testing.assert_array_equal(ordered, [mask(55, 125), mask(5, 65)])
    assert inputs.prepare((160, 100), [WIDE, WIDE], ordered[::-1], poses)[1] == 'unanchored_mask'
    assert inputs.for_people(state, 1, right, [1, None]) is None
    del state.matches[3]
    assert inputs.for_people(state, 1, right, [1, 0]) is None


@pytest.mark.parametrize('masks,reason', [
    (None, 'missing_mask'), ([mask()], 'missing_mask'),
    ([mask(), mask().T], 'invalid_mask'), ([mask(), mask().astype(float)], 'invalid_mask'),
    ([mask(), mask()], 'duplicate_mask'), ([mask(), mask(21, 61)], 'ambiguous_masks'),
    ([mask(), mask(100, 130)], 'small_mask')])
def test_bad_pair_uses_plain_boxes_for_both_people(masks, reason):
    with Image.new('RGB', (160, 100)) as im:
        w, calls = pipeline(rf_contact_mesh_mask_conditioning=True)
        state = SimpleNamespace(image=im, settings=w.settings, workflow=w)
        report = {}
        mesh.evidence(state, [WIDE, WIDE], report, masks=masks)
        assert calls == [[WIDE, WIDE]] and report['mesh_conditioning'] == reason
        note = detection_phases._contact_details({'rf_negative_check': report})
        assert f'3D input=boxes ({reason})' in note


def test_cache_follows_box_and_mask_together_and_respects_single_fit():
    with Image.new('RGB', (160, 100)) as im:
        w, calls = pipeline(rf_contact_mesh_mask_conditioning=True)
        w.contact_mesh.predict = lambda image, boxes, *, masks: calls.append(masks) or [mask(), mask(60, 100)]
        state = SimpleNamespace(image=im, settings=w.settings, workflow=w)
        boxes = [[20, 10, 60, 90], [60, 10, 100, 90]]
        planes = [mask(), mask(60, 100)]
        result = mesh.evidence(state, boxes, {}, masks=planes)
        reverse = mesh.evidence(state, boxes[::-1], {}, masks=planes[::-1])
        np.testing.assert_array_equal(reverse, result[::-1])
        planes[0][15, 25] = False
        assert mesh.evidence(state, boxes, {}, masks=planes) is None
        assert mesh.evidence(state, boxes, {}) is None
        assert len(calls) == 1 and budget(im, w.settings).used == {'rf_contact_mesh': 2}


def test_negative_mask_veto_uses_pre_subtraction_owner_in_second_slot():
    with Image.new('RGB', (160, 100)) as im:
        w, calls = pipeline(rf_contact_mesh_mask_conditioning=True)
        w.contact_mesh.predict = lambda image, boxes, *, masks: calls.append(masks) or [mask(), mask(60, 100)]
        state = SimpleNamespace(image=im, settings=w.settings, workflow=w, indices=[2, 0],
                                matches={2: Proposal(4, mask(), .9)})
        points = np.stack([pose_points(), pose_points() + [40, 0]])
        check = SimpleNamespace(state=state, xy=points, valid=np.ones((2, 17), bool), bounds=[WIDE, WIDE])
        before, after = mask(60, 100), mask(60, 67)
        assert mesh.conflicts(check, 1, before, after, {})
        np.testing.assert_array_equal(calls[0], [mask(), before])


def test_rank_uses_only_undisputed_foreground():
    with Image.new('RGB', (40, 20)) as im:
        state, ranked = example(im)
        state.settings['rf_contact_mesh_mask_conditioning'] = True
        calls = []
        original = state.workflow.contact_mesh.predict
        state.workflow.contact_mesh.predict = lambda im, boxes, *, masks: calls.append(masks) or original(im, boxes)
        assert mesh.choose(state, ranked, {}) is ranked[1][1]
        np.testing.assert_array_equal(calls[0], [a.mask & b.mask for a, b in
                                                zip(ranked[0][1].proposals, ranked[1][1].proposals)])


def test_meta_receives_unmodified_rgb_and_ordered_masks_visible_in_tune(monkeypatch):
    monkeypatch.setattr(torch.cuda, 'device', lambda dev: nullcontext())
    calls = []
    model = object.__new__(mesh.Mesh)
    model.device = 'cpu'
    encoder = dict(MASK_EMBED_TYPE='v2')
    model.estimator = SimpleNamespace(cfg=SimpleNamespace(MODEL=SimpleNamespace(PROMPT_ENCODER=encoder)),
                                      process_one_image=lambda rgb, **kw: calls.append((rgb, kw)) or [])
    boxes = [[20, 10, 60, 90], [60, 10, 100, 90]]
    masks = np.array([mask(), mask(60, 100)], dtype=np.uint8)
    with Image.new('RGBA', (160, 100), (190, 26, 17, 200)) as im, detection_phases.capture(im) as history:
        model.predict(im, boxes)
        assert 'masks' not in calls[0][1] and len(history.phases) == 1
        model.predict(im, boxes, masks=masks)
        rgb, options = calls[1]
        assert rgb[0, 0].tolist() == [190, 26, 17] and options['inference_type'] == 'body'
        assert options['use_mask'] and options['masks'] is masks
        np.testing.assert_array_equal(options['bboxes'], boxes)
        phase = history.phases[-1]
        assert phase.title == 'SAM 3D Body | RF mask inputs'
        for i, person in enumerate(phase.people):
            assert person.bounds == tuple(boxes[i])
            assert person.mask == (masks[i].shape, np.packbits(masks[i]).tobytes())
        encoder.clear()
        with pytest.raises(ValueError, match='mask conditioning'):
            model.predict(im, boxes, masks=masks)

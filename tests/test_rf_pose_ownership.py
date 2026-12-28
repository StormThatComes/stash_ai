"""Paired pose ownership on sparse frames. No model files or network required."""
from types import SimpleNamespace
import json

import numpy as np
from PIL import Image
import pytest

from stash_ai.recognition import rf_pose_conflicts as conflicts, rf_pose_guard as guard
from stash_ai.recognition import rf_instances, rf_contact_rtmo, rf_workflow
from stash_ai.recognition.body_collection import collect
from stash_ai.recognition.config import defaults
from stash_ai.recognition.detection_phases import _contact_details
from stash_ai.recognition.fragmentation_records import quality_record
from stash_ai.recognition.inspection_overlays import render
from stash_ai.recognition.pose_deduplication import DeduplicatedPMPose
from stash_ai.recognition.pose_deduplication_config import defaults as policy
from stash_ai.recognition.prompt_recovery import face_inputs
from stash_ai.recognition.refinement_budget import budget
from stash_ai.recognition.rf_mask_lifecycle import trace
from tests.test_recognition_rf_workflow import pipeline, prediction, pose_points, mask
from tests.test_rf_exclusive_contact import contact, _confident_overlap


@pytest.mark.parametrize('negative', [True, False])
@pytest.mark.parametrize('rerank', [True, False])
@pytest.mark.parametrize('reverse', [True, False])
def test_exclusive_pair_accepts_both_switches_without_restoring_shared_pixels(
        monkeypatch, negative, rerank, reverse):
    from stash_ai.recognition.rf_selection import Replay
    raw = _confident_overlap(monkeypatch, 31)
    rows, seen = contact(rf_rerank_candidates=rerank, rf_negative_enabled=negative, reverse=reverse)
    assert sorted(seen) == [20, 60]
    for row, own, peer in zip(rows, raw, reversed(raw)):
        assert row['mask_valid'] and row['mask_instance'] == own.query
        assert row['rf_pose']['pose_ownership']['result'] == 'separated'
        assert row['rf_exclusive_peers'] == [peer.query]
        assert row['retry_budget']['used']['rf_exclusive_pair'] == 2
        if rerank:
            assert row['rf_pose']['ranking']['selected'] == own.query
        replay = Replay(pipeline(), None)
        assert np.array_equal(replay.predict_record(row, [], [])[0], own.mask & ~peer.mask)


def test_negative_subtraction_keeps_exclusive_replay_marker(monkeypatch):
    from stash_ai.recognition.rf_negative_mask import NegativeMask
    from stash_ai.recognition.rf_selection import Replay
    raw = _confident_overlap(monkeypatch, 31)

    def cut(self, i, variant, check, assess, positive, negative, record):
        proposal = variant[0].copy()
        proposal[84:] = False
        edited = proposal, variant[1]
        rank, cleaned, box, failure, edits = assess(edited)
        assert failure is None
        record['rf_negative_check'] = dict(source='peer', result='applied')
        edits.update(mask_instance=check[4]['mask_instance'], rf_negative=dict(cut=84))
        return edited, (rank, cleaned, box, failure, edits)

    def replay(workflow, image, original, saved):
        assert not original[50, 65]
        original[saved['cut']:] = False
        return original

    monkeypatch.setattr(NegativeMask, 'correct', cut)
    monkeypatch.setattr('stash_ai.recognition.rf_negative_mask.replay', replay)
    rows, _ = contact(rf_negative_enabled=True, rf_rerank_candidates=True)
    for row, own, peer in zip(rows, raw, reversed(raw)):
        assert row['rf_negative'] == {'cut': 84}
        assert row['rf_exclusive_peers'] == [peer.query]
        expected = own.mask & ~peer.mask
        expected[84:] = False
        assert np.array_equal(Replay(pipeline(), None).predict_record(row, [], [])[0], expected)


BOXES = [[10, 5, 95, 95], [16, 5, 135, 95]]
ARM = [5, 7, 9]


def two_people():
    return prediction([pose_points(), pose_points() + [52, 0]])


def state_for(image, **options):
    flow = pipeline(**options)
    state = image._rf_state = rf_workflow.Frame(flow, image, BOXES)
    state.dedup_settings = dict(policy(), enabled=True, box_context_retry=True, partial_pose_recovery=True)
    state.matches = {}
    state.active = {0, 1}
    return state


def masks():
    return {i: rf_instances.Proposal(i, mask(l, r), .97)
            for i, (l, r) in enumerate(((20, 60), (70, 116)))}


@pytest.mark.parametrize('chain', [[5, 7, 9], [6, 8, 10], [11, 13, 15], [12, 14, 16], [7, 9]])
@pytest.mark.parametrize('reverse', [False, True])
def test_only_the_borrower_loses_the_copied_limb(chain, reverse):
    with Image.new('RGB', (160, 100)) as im:
        state = state_for(im)
        state.matches = masks()
        original = two_people()
        raw = two_people()
        raw[0][1, chain] = raw[0][0, chain]
        order = [1, 0] if reverse else [0, 1]
        state.indices = order
        boxes = [BOXES[i] for i in order]
        values = raw[0][order], raw[1][order], {k:v[order] for k,v in raw[2].items()}
        guard.guard(state, boxes, values, {})
        owner, borrower = order.index(0), order.index(1)
        np.testing.assert_array_equal(values[0][owner], original[0][0])
        assert (values[0][borrower, chain] == -1).all()
        assert (values[1][borrower, chain] == 0).all()
        assert state.trace[1]['pose_ownership']['source'] == 'peer_mask'
        assert state.trace[1]['pose_ownership']['peer_index'] == 0
        assert state.trace[0]['pose_ownership']['result'] == 'retained'
        records = [dict(bounds=box, rf_pose=state.trace[i]) for box, i in zip(boxes, order)]
        guard.finish(values, records, state.dedup_settings)
        assert 'pose_ownership_blocked' not in records[borrower]
        assert records[borrower]['joint_ownership_withheld'] == chain


@pytest.mark.parametrize('shared', [[], [9], [7, 9]])
def test_touching_or_unverified_endpoints_do_not_trigger_without_masks(shared):
    with Image.new('RGB', (160, 100)) as im:
        state = state_for(im)
        raw = two_people()
        raw[0][1, shared] = raw[0][0, shared]
        guard.guard(state, BOXES, raw, {})
        assert state.trace == [{}, {}]


def test_face_vote_requires_unique_head_and_foreground():
    xy = pose_points()
    valid = np.ones(17, bool)
    own, peer = masks().values()
    face = SimpleNamespace(box=[28, 12, 15, 15], landmarks=[])
    assert conflicts.face_vote([face], xy, valid, own, [peer]) == 1
    assert conflicts.face_vote([face], xy, valid, peer, [own]) == -1
    assert conflicts.face_vote([face, face], xy, valid, own, [peer]) == 0
    assert conflicts.face_vote([face], xy, valid, own, [own]) == 0


def test_independent_assigned_pair_scored_together_and_anchored_by_faces():
    from stash_ai.recognition.rf_exclusive_pose import resolve
    with Image.new('RGB', (160, 100)) as im:
        state = state_for(im, rf_rerank_candidates=True, rf_negative_enabled=True)
        state.margins = {0: .5, 1: .6}
        state.matches = masks()
        state.workflow.refined.pose.predict_many = lambda frames: [
            prediction(pose_points() + ([52, 0] if box[0] == 70 else [0, 0]))
            for image, (box,) in frames]
        raw = two_people()
        raw[0][1, ARM] = raw[0][0, ARM]
        rows = [(raw[0][[i]], raw[1][[i]], {k:v[[i]] for k,v in raw[2].items()}) for i in range(2)]
        faces = [SimpleNamespace(box=[x, 12, 15, 15], landmarks=[]) for x in (28, 80)]
        with face_inputs([(im, faces)]):
            assert resolve(state, rows, raw)
        assert state.trace[0]['pose_ownership']['pairs_tested'] == 2
        assert state.trace[0]['pose_ownership']['source'] == 'initial'
        assert all(t['pose_ownership']['face_anchor'] for t in state.trace)
        assert state.trace[1]['pose_ownership']['peer'] == ARM
        assert np.array_equal(rows[1][0][0], two_people()[0][1])


@pytest.mark.parametrize('mode', ['confirmed', 'ambiguous', 'disabled', 'exhausted'])
def test_optional_rtmo_votes_only_for_uniquely_matched_people(monkeypatch, mode):
    calls = []
    def check(*args):
        points, conf, _ = two_people()
        if mode == 'ambiguous':
            points[1, ARM] = points[0, ARM]
        calls.append(True)
        return 0, points, conf, np.ones(2)

    monkeypatch.setattr(rf_contact_rtmo, '_predict', check)
    with Image.new('RGB', (160, 100)) as im:
        state = state_for(im, rf_contact_rtmo=mode != 'disabled', max_retry_jobs_per_cue=int(mode != 'exhausted'))
        raw = two_people()
        raw[0][1, ARM] = raw[0][0, ARM]
        guard.guard(state, BOXES, raw, {})
        assert len(calls) == int(mode in ('confirmed', 'ambiguous'))
        assert budget(im, state.settings).used.get('rf_contact_rtmo', 0) == len(calls)
        assert state.trace[0]['pose_ownership']['result'] == ('retained' if mode=='confirmed' else 'withheld')
        assert state.trace[1]['pose_ownership']['withheld'] == ARM
        assert (raw[0][0, ARM] == -1).all() == (mode != 'confirmed')
        assert (raw[0][1, ARM] == -1).all()


def test_rtmo_can_use_a_reserved_contact_job_and_share_the_result(monkeypatch):
    calls = []

    def check(*args):
        points, conf, _ = two_people()
        calls.append(True)
        return 0, points, conf, np.ones(2)

    monkeypatch.setattr(rf_contact_rtmo, '_predict', check)
    with Image.new('RGB', (160, 100)) as im:
        state = state_for(im, rf_contact_rtmo=True, rf_contact_recovery=True,
                          rf_contact_reserve_jobs=12, max_retry_jobs_per_cue=16)
        allowance = budget(im, state.settings)
        assert allowance.admit('rf_rotation', 4)
        assert allowance.admit('box_context', 2)
        raw = two_people()
        raw[0][1, ARM] = raw[0][0, ARM]
        guard.guard(state, BOXES, raw, {})
        assert state.trace[0]['pose_ownership']['rtmo'] == 'confirmed'
        assert np.all(raw[1][0, ARM] > 0) and not raw[1][1, ARM].any()
        assert len(rf_contact_rtmo.views(state, limit=1)) == 1
        assert len(calls) == 1 and allowance.remaining == 9


def test_maskless_collision_keeps_two_retries_within_cue_budget():
    class Pose:
        batch_size = 1
        def predict_many(self, frames):
            outputs = []
            for view, (box,) in frames:
                xy = pose_points()
                row = prediction(xy)
                row[1][:] = 0
                row[1][0, ARM] = .95
                outputs.append(row)
            return outputs

    flow = pipeline([], Pose(), rf_rotation='adaptive', max_retry_jobs_per_cue=3)
    flow.pipeline = DeduplicatedPMPose(flow.refined.pose,
        dict(policy(), enabled=True, box_context_retry=True, partial_pose_recovery=True), flow.refined)
    with Image.new('RGB', (160, 100)) as im:
        result = flow.predict(im, BOXES)
        assert budget(im, {}).used == {'rf_local': 1, 'box_context': 2}
        assert budget(im, {}).remaining == 0
    assert result[4]['kept_indices'] == [0, 1]
    assert not result[1].any()
    assert all(r['pose_ownership_blocked'] for r in result[3])
    for record in result[3]:
        assert 'left_wrist' in _contact_details(record)
        audit = quality_record(dict(rf_quality=trace(record, None, None)))['rf_quality']['pose_ownership']
        assert audit['shared'] == ARM and audit['distances_px'] == [0., 0., 0.]
        assert audit['withheld'] == ARM and audit['retry_reason'] == 'no_independent_core'
        assert 'pixels' not in audit and 'tolerance_px' not in audit
        json.dumps(audit, allow_nan=False)


def test_late_pass_cannot_restore_previous_copy_but_can_measure_a_new_joint():
    with Image.new('RGB', (160, 100)) as im:
        state = state_for(im)
        state.matches = masks()
        raw = two_people()
        raw[0][1, ARM] = raw[0][0, ARM]
        guard.guard(state, BOXES, raw, {})
        final = two_people()
        final[0][1, 7] = final[0][0, 7]
        records = [dict(bounds=b, rf_pose=t) for b, t in zip(BOXES, state.trace)]
        guard.finish(final, records, state.dedup_settings)
        assert records[1]['joint_ownership_withheld'] == [7]
        assert final[1][1, 5] > 0 and final[1][1, 9] > 0
        assert final[1][1, 7] == 0
        assert final[0][1, 7].tolist() == [-1, -1]
        assert all(values[1, 7] == 0 for values in final[2].values())


def test_body_collection_never_encodes_an_ambiguous_fragment():
    config = SimpleNamespace(data=defaults())
    config.data['sapiensid']['collection']['measure_kim_blur'] = False
    config.data['execution']['scan_cpu_workers'] = 1
    person = dict(bounds=BOXES[0], keypoints=pose_points().tolist(), score=.99,
                  pose_refinement=dict(pose_ownership_blocked=True))
    model = SimpleNamespace(frame_people=[person], face_matches=[],
                            person_geometry=lambda *_: pytest.fail('ambiguous body reached encoder'))
    items = []
    pipeline = SimpleNamespace(collect_items=lambda db, image, values: items.extend(values))
    with Image.new('RGB', (160, 100)) as im:
        collect(pipeline, None, model, config, '2b52fcba-8100-40be-903c-dd51cd8d9695',
                0, 0., im, [], [], expected='fixture')
    (_, metadata, *_), value = items[0]
    assert value is None
    assert metadata['identity_rejection'] == 'person_pose_ownership_conflict'
    assert 'person_pose_ownership_conflict' in metadata['quality']['collection_failures']


def test_inspect_marks_original_location_without_mutating_the_image():
    with Image.new('RGB', (160, 100)) as im:
        body = dict(bounds=BOXES[0], keypoints=[[-1, -1]]*17,
                    pose_refinement=dict(rf_pose=dict(pose_ownership=dict(withheld=[5], pixels=[[40,40]]))))
        geometry = dict(bounds=[0,0,160,100], notes=[], shapes=[dict(kind='body', selected=True, geometry=body)])
        annotated, caption = render(im, geometry)
        assert 'Withheld pose joints' in caption
        assert annotated.getpixel((40, 40)) == (255,80,40)
        assert im.getpixel((40, 40)) == (0,0,0)
        annotated.close()


def test_nearly_identical_boxes_with_independent_masks_keep_their_true_owner():
    with Image.new('RGB', (160, 100)) as im:
        state = state_for(im)
        state.independent = {0, 1}
        state.matches = masks()
        raw = two_people()
        raw[0][1] = raw[0][0]
        guard.guard(state, [BOXES[1]]*2, raw, {})
        assert np.all(raw[1][0] > 0) and not raw[1][1].any()
        assert state.trace[1]['pose_ownership']['withheld'] == list(range(17))


def test_four_point_policy_and_disabled_recovery_leave_partial_arm_alone():
    with Image.new('RGB', (160, 100)) as im:
        for options in (dict(partial_min_shared_points=4), dict(partial_pose_recovery=False)):
            state = state_for(im)
            state.dedup_settings.update(options)
            state.matches = masks()
            raw = two_people()
            raw[0][1, ARM] = raw[0][0, ARM]
            guard.guard(state, BOXES, raw, {})
            assert state.trace == [{}, {}]


def test_legacy_recovery_profiles_never_reuse_their_pose_cache():
    from stash_ai.recognition import pose_refinement_config as rules
    from stash_ai.recognition.inference_contracts import pose as inference
    from stash_ai.recognition.body_observations import contract, compatible_contracts
    cfg = SimpleNamespace(data=defaults())
    pose = cfg.data['sapiensid']['pose']
    pose.update(backend='pmpose', detector='rfdetr_xl')
    s = pose['refinement']
    s.update(enabled=True, backend='rfdetr_seg_large', rf_mask_first=True, mode='all',
             rf_negative_enabled=True, rf_rerank_candidates=True)
    with rules.previous_frame_ownership(14):
        old = contract(cfg)
        before = inference(cfg)
    assert old != contract(cfg) and old in compatible_contracts(cfg)[1:]
    assert before != inference(cfg)
    s['rf_local_retry'] = False
    with rules.previous_frame_ownership(14):
        disabled = inference(cfg)
    assert disabled == inference(cfg)


def test_fragmentation_export_rejects_arbitrary_pose_fields():
    event = dict(result='withheld', source='private text', rtmo='disabled',
                 pixels=[[10, 20]], tolerance_px=[4.5], own=[1, 5, True, 17, -1],
                 peer={'private': 1}, shared=[5, 7], distances_px=[1.0, float('nan')])
    stored = quality_record(dict(rf_quality=dict(pose_ownership=event)))
    assert stored['rf_quality']['pose_ownership'] == dict(
        result='withheld', rtmo='disabled', own=[1, 5], shared=[5, 7])


def test_new_collision_after_masked_pose_is_checked_before_encoding(monkeypatch):
    monkeypatch.setattr(rf_contact_rtmo, 'views', lambda *_a, **_kw: pytest.fail('late inference'))
    with Image.new('RGB', (160, 100)) as im:
        state = state_for(im, rf_contact_rtmo=True)
        state.matches = masks()
        guard.guard(state, BOXES, two_people(), {})
        final = two_people()
        final[0][1, ARM] = final[0][0, ARM]
        records = [dict(bounds=b, status='refined', rf_pose=t) for b, t in zip(BOXES, state.trace)]
        guard.finalize(state, final, records)
        assert np.all(final[1][0] > 0) and not final[1][1, ARM].any()
        assert records[1]['joint_ownership_withheld'] == ARM
        assert records[1]['rf_pose']['pose_ownership']['late_pass']
        assert not records[1].get('pose_ownership_blocked')

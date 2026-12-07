from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from stash_ai.recognition import detection_phases, pose_deduplication_audit
from stash_ai.recognition.config import defaults as config_defaults
from stash_ai.recognition.pose_deduplication import DeduplicatedPMPose
from stash_ai.recognition.pose_deduplication_config import contract, defaults
from stash_ai.recognition.pose_fragment_ownership import copied_fragments, withhold_copied_points
from stash_ai.recognition.pose_masks import ConfidencePose, PoseMasks
from stash_ai.recognition.pose_refinement_config import defaults as mask_defaults
from stash_ai.recognition.sapiensid_backend import SapiensIDFaces
from tests.test_recognition_pose_refinement import Segmenter


BOXES = [[10, 5, 205, 149], [105, 63, 239, 149]]
POLICY = dict(defaults(), enabled=True, partial_pose_recovery=True, min_keypoint_score=.4,
              min_visibility=0., min_presence=0.)


def partial_poses():
    points = np.full((2, 17, 2), -1., dtype=np.float32)
    points[0] = [[55,32], [49,27], [61,27], [41,35], [69,35], [90,48], [93,78],
                 [156,91], [72,90], [127,109], [64,103], [174,60], [165,103],
                 [175,123], [171,125], [183,138], [184,141]]
    points[1, [5,7,9,12,16]] = [[90,48], [156.5,91], [127,110.5], [165,98.5], [217,130]]
    scores = np.full((2,17), .05, dtype=np.float32)
    scores[0] = .94
    scores[0,12] = .53
    scores[1, [5,7,9,12,16]] = [.82,.91,.80,.401,.48]
    return points, scores, dict(presence=scores.copy(), visibility=scores.copy())


class CoverageMask(Segmenter):
    def __init__(self):
        super().__init__()
        self.inputs = []

    def predict(self, points, negative=()):
        self.inputs.append((points.copy(), np.asarray(negative).copy()))
        mask = np.zeros((150,240), dtype=bool)
        mask[18:122, 32:184] = True
        return mask, .9


@pytest.mark.parametrize('reverse', [False, True])
@pytest.mark.parametrize('enabled', [False, True])
def test_fragment_preserves_owner_mask_and_both_detections(reverse, enabled):
    raw = partial_poses()
    order = [1, 0] if reverse else [0, 1]
    owner, person = order.index(0), order.index(1)
    boxes = [BOXES[i] for i in order]
    model = ConfidencePose(SimpleNamespace(batch_size=4, predict_many=lambda frames: [
        (raw[0][order], raw[1][order]) for _ in frames]))
    masks = CoverageMask()
    policy = dict(POLICY, partial_pose_recovery=enabled)
    settings = dict(mask_defaults(), enabled=True, mode='all', pose_second_pass=False,
                    mask_keypoint_filtering=False, negative_limb_prompts=True,
                    recover_prompt_points=True, min_keypoint_score=.4, min_presence=0.,
                    min_visibility=0., min_prompt_points=1, max_prompt_points=8,
                    max_foreign_coverage=.12)
    pipeline = DeduplicatedPMPose(model, policy, PoseMasks(model, masks, settings))
    with Image.new('RGB', (240,150)) as image, pose_deduplication_audit.capture(image) as reports, \
            detection_phases.capture(image, backend='sapiens') as history:
        result = pipeline.predict(image, boxes)
        assert result[4]['kept_indices'] == [0,1]
        if not enabled:
            assert [r['reason'] for r in result[3]] == ['foreign_core_in_mask'] * 2
            return
        assert reports[0]['copied_fragments'] == result[4]['copied_fragments']
        assert any('copied left_elbow, left_wrist' in p.note for stage in history.phases for p in stage.people)
    fragment, = result[4]['copied_fragments']
    assert (fragment['owner_index'], fragment['person_index']) == (owner, person)
    assert fragment['disputed_hip'] == 12
    assert fragment['owner_core_indices'] == [0,1,2,3,4,5,6,11,12]
    assert fragment['withheld_indices'] == [7, 9, 12]
    np.testing.assert_array_equal(result[0][owner], raw[0][0])
    np.testing.assert_array_equal(result[0][person,16], raw[0][1,16])
    assert result[3][owner]['mask_valid']
    assert result[3][person]['reason'] == 'no_reliable_prompts'
    assert result[3][person]['joint_ownership_withheld'] == [7, 9, 12]
    assert len(masks.inputs) == 1 and not masks.inputs[0][1].size
    data = config_defaults()
    data['sapiensid']['pose'].update(backend='sapiens', deduplication=policy, refinement=settings)
    adapter = object.__new__(SapiensIDFaces)
    adapter.config = SimpleNamespace(data=data)
    people = adapter._people(boxes, [.9,.65], *result)
    assert people[person]['pose_deduplication']['copied_fragment'] == fragment
    assert all(people[person]['keypoint_states'][i] == 'conflicted' for i in (7,9,12))


@pytest.mark.parametrize('case', ['touching_wrist', 'two_supported_arms', 'collapsed_segment',
                                  'missing_owner_head', 'outside_overlap', 'torso_only', 'two_owners'])
def test_contact_and_ambiguous_evidence_stay_unchanged(case):
    xy, scores, _ = partial_poses()
    boxes = deepcopy(BOXES)
    settings = POLICY.copy()
    if case == 'touching_wrist':
        xy[1,7] += [15, 0]
    elif case == 'two_supported_arms':
        xy[1,5] = [135,78]
    elif case == 'collapsed_segment':
        xy[:,9] = xy[:,7]
    elif case == 'missing_owner_head':
        scores[0,:5] = 0
    elif case == 'outside_overlap':
        settings['partial_min_overlap'] = .9
    elif case == 'torso_only':
        settings['partial_min_shared_points'] = 4
    else:
        boxes.append([0, 0, 200, 145])
        xy = np.concatenate((xy, xy[:1]))
        scores = np.concatenate((scores, scores[:1]))
    raw = xy, scores, dict(presence=scores.copy(), visibility=scores.copy())
    assert copied_fragments(boxes, raw, settings) == []


@pytest.mark.parametrize('witness', ['second_hip', 'same_side_knee', 'distant_hip', 'stronger_hip'])
def test_copied_arm_does_not_disqualify_supported_or_distinct_hip(witness):
    raw = partial_poses()
    xy, scores, probabilities = raw
    if witness in ('second_hip', 'same_side_knee'):
        index = 11 if witness == 'second_hip' else 14
        xy[1,index] = [204,118]
        scores[1,index] = .9
        for values in probabilities.values():
            values[1,index] = .9
    elif witness == 'distant_hip':
        xy[1,12] += [15,0]
    else:
        scores[1,12] = .85
    fragment, = copied_fragments(BOXES, raw, POLICY)
    assert fragment['indices'] == [7,9] and fragment['disputed_hip'] is None


def test_independent_later_measurement_survives_and_copied_fallback_stays_withheld():
    raw = partial_poses()
    fragments = copied_fragments(BOXES, raw, POLICY)
    later = deepcopy(raw)
    later[0][1,9] = [212,105]
    withhold_copied_points(later, fragments, BOXES, POLICY)
    assert fragments[0]['withheld_indices'] == [7,12]
    np.testing.assert_array_equal(later[0][1,9], [212,105])
    assert np.all(later[0][1,[7,12]] == -1)
    assert all(np.all(values[1,[7,12]] == 0) for values in (later[1], *later[2].values()))


def test_new_independent_root_and_elbow_support_a_touching_wrist_and_hip():
    raw = partial_poses()
    fragments = copied_fragments(BOXES, raw, POLICY)
    later = deepcopy(raw)
    later[0][1, [5,7]] = [[210,85], [165,120]]
    withhold_copied_points(later, fragments, BOXES, POLICY)
    assert fragments[0]['withheld_indices'] == []
    np.testing.assert_array_equal(later[0][1, [9,12]], raw[0][1, [9,12]])


def test_only_active_fragment_policy_refreshes_cached_poses():
    assert contract(POLICY)['version'] != contract(defaults())['version']
    assert contract(dict(POLICY, partial_min_shared_points=4))['version'] == contract(defaults())['version']


def test_neighbour_loaded_outside_batch_cannot_supply_withheld_temporal_prompts():
    from stash_ai.recognition.perspective_shots import advance
    from stash_ai.recognition.pose_context import contexts
    from stash_ai.recognition.pose_deduplication import select, surviving_poses

    raw = partial_poses()
    _, selected = surviving_poses(BOXES, raw, select(BOXES, raw, POLICY), POLICY)
    owner = SimpleNamespace(settings=POLICY, pose=SimpleNamespace(predict_many=lambda frames: [raw]))
    source = SimpleNamespace(cues=range(2), frames_indices=lambda wanted: (
        (i, None, Image.new('RGB', (240,150))) for i in wanted))
    detector = SimpleNamespace(config=SimpleNamespace(data={'sapiensid': {'pose': {'deduplication': POLICY}}}),
                               detect=lambda image, *, faces, force_pose, _defer: _defer.append((image, faces, BOXES, [])))
    with Image.new('RGB', (240,150)) as image:
        image._recognition_cue_signature = advance(image, 0, None, evidence=True)
        image._recognition_scan = 'scan'
        image._recognition_pose_source = source, detector
        neighbours = contexts(owner, [(image, BOXES)], [selected])
    for cue in (0, 1):
        strong, weak = neighbours['scan', cue][1]
        assert {7, 9, 12} <= strong[1].keys()
        assert weak[1].keys() == {16}
    assert raw[0][1,7,0] > 0  # Preparing either context preserves the cached raw pose.

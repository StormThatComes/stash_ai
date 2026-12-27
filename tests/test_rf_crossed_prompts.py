"""A rival's occluded joint must not erase a complete independent torso."""
from types import SimpleNamespace
import numpy as np
from PIL import Image
import pytest

from stash_ai.recognition import pose_refinement_config as rules
from stash_ai.recognition.body_observations import compatible_contracts, contract
from stash_ai.recognition.config import defaults
from stash_ai.recognition.fragmentation_records import quality_record
from stash_ai.recognition.rf_mask_lifecycle import trace
from tests.test_recognition_rf_workflow import pipeline, prediction, pose_points, mask


def view(cross=(5,), *, score=.95, missing=(), peer_missing=(), reverse=False, **settings):
    boxes = [[20, 10, 78, 90], [48, 10, 112, 90]]
    a, b = mask(20, 60), mask(60, 112)
    first, second = pose_points(), pose_points() + [52, 0]
    for j in cross:
        second[j, 0] = 54
    first[list(missing)] = -1
    second[list(peer_missing)] = -1
    inputs = [prediction(first), prediction(second)]
    if reverse:
        boxes.reverse()
        inputs.reverse()
    pose = SimpleNamespace(batch_size=2, predict_many=lambda frames: inputs)
    workflow = pipeline([(31, a, .98), (44, b, score)], pose,
                        rf_rotation='off', max_foreign_coverage=.05, min_prompt_points=1, max_prompt_points=8,
                        recover_prompt_points=True, **settings)
    with Image.new('RGB', (160, 100)) as image:
        result = workflow.predict(image, boxes)
    assert np.all(inputs[int(not reverse)][1] == np.float32(.95))
    return result[3][::(-1 if reverse else 1)], result[1][int(not reverse)]


@pytest.mark.parametrize('reverse', [True, False])
@pytest.mark.parametrize('cross', [(5,), (6, 12)])
def test_disputed_joint_is_neither_a_positive_nor_a_veto(cross, reverse):
    (owner, rival), scores = view(cross, reverse=reverse)
    assert owner.get('mask_valid') and rival.get('mask_valid')
    assert owner['mask_instance'] == 31 and rival['mask_instance'] == 44
    assert not owner['foreign_prompt_hits']
    assert not set(cross).intersection(rival['support_indices'])
    assert not scores[list(cross)].any()
    assert rival['rf_pose']['disputed_torso'] == list(cross)
    assert owner['rf_pose']['opposing_prompts_removed'] == len(cross)
    projected = quality_record(dict(rf_quality=trace(rival, object(), None)))
    assert projected['rf_quality']['disputed_torso'] == list(cross)


@pytest.mark.parametrize('changes', [dict(cross=(0,)),dict(cross=(5,6)),dict(missing=(11,)),
    dict(score=.63),dict(peer_missing=(0,1,2,3,4,11,12)),dict(rf_local_retry=False),
    dict(rf_soft_masks=False),dict(min_recovery_mask_score=.97)])
def test_ambiguous_or_disabled_does_not_remove_negative_evidence(changes):
    (owner, rival), scores = view(**changes)
    assert not owner.get('mask_valid')
    assert 'disputed_torso' not in rival['rf_pose']
    assert scores[changes.get('cross',(5,))[0]] > 0


def test_frozen_proposals_stay_rivals_only():
    cfg = SimpleNamespace(data=defaults())
    pose = cfg.data['sapiensid']['pose']
    pose.update(backend='pmpose', detector='rfdetr_xl')
    pose['refinement'].update(enabled=True, backend='rfdetr_seg_large', rf_mask_first=True,
                              recover_prompt_points=True, mode='all')
    with rules.previous_frame_ownership(2):
        prior = contract(cfg)
    assert prior != contract(cfg)
    assert prior in compatible_contracts(cfg)[1:]

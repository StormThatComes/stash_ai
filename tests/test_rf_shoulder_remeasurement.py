"""One displaced shoulder cannot be repaired by a nearby performer's pose."""
from types import SimpleNamespace
import numpy as np
from PIL import Image
import pytest

from stash_ai.recognition import pose_refinement_config as rules
from stash_ai.recognition.body_observations import compatible_contracts, contract
from stash_ai.recognition.config import defaults
from tests.test_recognition_rf_workflow import pipeline, prediction, pose_points, mask


def view(*, drift=False, weak=False, peer=False, **settings):
    box = [20, 10, 70, 90]
    xy = pose_points()
    xy[:6] = -1
    xy[6] = [62, 33]
    first = prediction(xy)
    other = prediction(pose_points() + [60,0])
    trial = prediction(pose_points())
    trial[0][0,:6] = -1
    if drift:
        trial[0][0, 11] += [15, 8]
    if weak:
        trial[2]['visibility'][0, 6] = 0
    calls = []

    def predict(frames):
        calls.append(len(frames))
        return [first, other] if len(calls)==1 else [trial]

    flow = pipeline([(31, mask(), .98), (44, mask(60 if peer else 80, 120), .98)],
                    SimpleNamespace(batch_size=2, predict_many=predict),
                    mode='all', rf_rotation='off', min_prompt_points=1, **settings)
    with Image.new('RGB', (160, 100)) as image:
        result = flow.predict(image, [box, [78, 10, 120, 90]])
    assert first[0][0, 6, 0] == 62
    return result, calls


def test_remeasure_instead_of_skipping_a_shoulder_gate():
    (points, _, _, records), calls = view()
    assert calls == [2, 1]
    assert records[0]['mask_valid'] and records[0]['mask_instance'] == 31
    assert records[0]['rf_pose']['remeasured_shoulder'] == 6
    assert np.array_equal(points[0,6], pose_points()[6])


@pytest.mark.parametrize('options', [dict(drift=True),dict(weak=True),dict(peer=True),
    dict(max_retry_jobs_per_cue=0),dict(rf_local_retry=False),dict(rf_soft_masks=False)])
def test_no_measurement_without_independent_support(options):
    (points, _, _, records), calls = view(**options)
    assert 'remeasured_shoulder' not in records[0]['rf_pose']
    assert points[0, 6, 0] == 62


def test_old_shoulder_data_only_supplies_rivals():
    cfg = SimpleNamespace(data=defaults())
    pose = cfg.data['sapiensid']['pose']
    pose.update(backend='pmpose', detector='rfdetr_xl')
    pose['refinement'].update(enabled=True, backend='rfdetr_seg_large', rf_mask_first=True, mode='all')
    with rules.previous_frame_ownership(6):
        prior = contract(cfg)
    assert prior != contract(cfg)
    assert prior in compatible_contracts(cfg)[1:]

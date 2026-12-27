"""A second crop may remeasure original points, never supply extra votes."""
from types import SimpleNamespace
import numpy as np
from PIL import Image
import pytest

from stash_ai.recognition import rf_rotation
from stash_ai.recognition.prompt_recovery import face_inputs
from stash_ai.recognition.pose_refinement_config import defaults
from tests.test_recognition_rf_workflow import prediction, pose_points


def run(monkeypatch, fail=None):
    from stash_ai.recognition.rf_unassigned import remeasure_head
    s = dict(defaults(), rf_rotation='adaptive', min_presence=0., min_visibility=0.)
    xyz = pose_points().astype(float)
    xyz[:3] = [[43,39],[37,32],[47,34]]
    original = prediction(xyz)
    later = prediction(xyz.copy())
    later[0][0,:3] = [[32,31],[26,22],[23,39]]
    later[0][0,6] = [12,12]
    face = SimpleNamespace(box=[20,15,32,34], landmarks=[[24,40],[25,20],[30,30],[41,38],[42,23]])
    faces = [face]
    mask = np.ones((100,100), dtype=bool)
    calls = []

    def rotated(pose, im, box, angle):
        calls.append(angle)
        return later
    monkeypatch.setattr(rf_rotation, 'rotated', rotated)
    if fail == 'nearby':
        faces.append(face)
    if fail == 'missing':
        original[1][0,0]=0
    if fail == 'mismatch':
        later[0][0,1] = [38,20]
    if fail == 'budget':
        s['max_retry_jobs_per_cue']=0
    if fail == 'rival':
        mask[30,30]=False
    if fail == 'off':
        s['rf_rotation']='off'
    if fail == 'already':
        original[0][0,:3]=later[0][0,:3]
    if fail == 'weak':
        later[1][0,2]=0
    if fail == 'flat':
        face.landmarks[1]=[40,39]
    owner=SimpleNamespace(config=None,refined=SimpleNamespace(pose=object()))
    with Image.new('RGB',(100,100)) as im, face_inputs([(im,faces)]):
        state=SimpleNamespace(image=im,settings=s,workflow=owner)
        result,angle=remeasure_head(state,mask,[0,0,100,100],original)
        if fail:
            assert result is original and angle is None
            if fail not in ('mismatch','weak'):
                assert not calls
        else:
            assert angle == -87 and calls==[-87]
            assert np.array_equal(result[0][0,:3],later[0][0,:3])
            assert np.array_equal(result[0][0,3:],original[0][0,3:])
            assert not np.array_equal(original[0],result[0])


def test_remeasure_in_original_frame_without_copying_face_landmarks(monkeypatch):
    run(monkeypatch)


@pytest.mark.parametrize('bad',['nearby','missing','mismatch','budget','rival','off','already','weak','flat'])
def test_non_unique_or_unsupported_measurement_never_replaces_the_original(monkeypatch,bad):
    run(monkeypatch,bad)


def test_remeasurement_policy_invalidates_only_affected_collection_contracts():
    from stash_ai.recognition.pose_refinement_config import previous_frame_ownership, contract
    settings = dict(defaults(), enabled=True, backend='rfdetr_seg_large', rf_mask_first=True,
                    mode='all', rf_soft_masks=True, rf_local_retry=True)
    for mode in ('off','quarter','targeted','adaptive'):
        settings.update(rf_rotation=mode)
        with previous_frame_ownership(8):
            prior = contract(settings)
        # Isolate the head retry from the later, rotation-independent
        # exclusive mask revision. Keep checking the live setting as well.
        with previous_frame_ownership(9):
            head_retry = contract(settings)
        enabled = mode in ('targeted', 'adaptive')
        assert (prior != head_retry) == enabled
        current = contract(settings)
        assert ('rf_unassigned_head' in current) == enabled
        assert prior['rf_exclusive_pair'] == 1 and current['rf_exclusive_pair'] == 2

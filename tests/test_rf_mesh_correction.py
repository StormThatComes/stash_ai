from types import SimpleNamespace as NS
from contextlib import contextmanager

import numpy as np
from PIL import Image
import torch

from stash_ai.recognition import rf_contact_mesh as mesh, sam_3d_body_passes as passes
from stash_ai.recognition.refinement_budget import budget
from stash_ai.recognition.rf_mesh_correction import improved
from tests.test_rf_mesh_prompts import pipeline
from tests.test_rf_mesh_quality import body, BOX, pose_points


def test_prompt_uses_mhr_indices_normalized_coordinates_and_confidence(monkeypatch):
    xy = pose_points()
    wrong = xy.copy()
    wrong[[13, 15], 0] += 11
    valid = np.arange(17) >= 11
    conf = np.ones(17)
    conf[13] = .45
    def output(points):
        return dict(mhr={k: torch.as_tensor(np.asarray([v])) for k, v in body(points).items()})
    def refine(batch, old, payload):
        assert payload.shape == (1, 2, 3)
        assert payload[0, :, 2].tolist() == [13., -2.]
        np.testing.assert_allclose(payload[0, 0, :2], xy[15]/100)
        return output(xy), payload
    model = NS(_full_to_crop=lambda batch, points: points/100-.5, run_keypoint_prompt=refine)
    @contextmanager
    def shared(*args):
        yield NS(run=lambda cond: output(wrong), model=model, batch={'img': torch.zeros(1)})
    monkeypatch.setattr(passes, 'shared', shared)
    w, _ = pipeline(rf_contact_mesh_keypoint_prompt=True)
    w.contact_mesh.estimator = NS(faces=np.array([[0,1,2], [0,2,3]]))
    with Image.new('RGB', (160,100)) as im:
        state = NS(workflow=w, image=im, settings=w.settings)
        report = {}
        assert mesh.evidence(state, [BOX], report, poses=[(xy, valid)], confidence=[conf])
        assert report['mesh_prompt']['accepted'] == [True]
        assert report['mesh_selected'] == ['boxes+points']
        assert budget(im, w.settings).used['rf_mesh_prompt'] == 1


def test_prompt_cannot_trade_the_other_leg_for_a_higher_score():
    xy = pose_points()
    old, new = xy.copy(), xy.copy()
    old[15, 0] += 10
    new[16, 0] -= 6
    assert not improved(NS(joints=old, score=.78), NS(joints=new, score=.9),
                        (xy, np.arange(17) >= 11), [15], BOX)

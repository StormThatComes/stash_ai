from types import SimpleNamespace as NS
import json

import numpy as np
from PIL import Image

from stash_ai.recognition import detection_phases, rf_contact_mesh as mesh
from stash_ai.recognition.rf_mesh_quality import COCO, coco, measure
from tests.test_recognition_pose_refinement import pose_points
from tests.test_rf_negative_mask import mask
from tests.test_rf_mesh_prompts import pipeline

BOX = [20, 10, 60, 90]


def body(points):
    projected = np.zeros((70, 2))
    projected[COCO] = points
    return dict(pred_vertices=[[-60, -40, 0], [-20, -40, 0], [-20, 40, 0], [-60, 40, 0]],
                pred_cam_t=[0, 0, 1], focal_length=1, pred_keypoints_2d=projected)


def test_mhr_wrist_and_knee_indices_and_missing_observations():
    raw = np.tile(np.arange(70)[:, None], (1, 2))
    assert coco(raw)[:, 0].tolist() == [*range(9), 62, 41, 9, 10, 11, 12, 13, 14]
    assert coco(raw[:17]) is None
    xy = pose_points()
    valid = np.arange(17) >= 11
    wrong = xy.copy()
    wrong[[13, 15], 0] += 12
    def score(p, conf=None):
        return measure(p, mask(), BOX, (160, 100), (xy, valid), conf)[1]
    conf = np.ones(17)
    conf[[13, 15]] = .1
    assert score(xy) == 1 > score(wrong, conf) > score(wrong)
    assert score(xy + 60) is None
    assert score(None) is None
    assert measure(xy, mask(), BOX, (160, 100), (xy, valid), peer=(xy, valid))[1] == 1


def test_real_review_path_partial_pose_and_overlay():
    w, _ = pipeline(rf_contact_mesh_pose_ranking=True)
    xy = pose_points()
    w.contact_mesh = NS(infer=lambda *args, **kw: [body(xy)], estimator=NS(faces=np.array([[0,1,2], [0,2,3]])))
    with Image.new('RGB', (160, 100)) as im, detection_phases.capture(im) as h:
        state = NS(workflow=w, image=im, settings=w.settings)
        report = {}
        pose = [(xy, np.arange(17) >= 11)]
        assert mesh.evidence(state, [BOX], report, poses=pose)[0].any()
        assert report['mesh_scores'][0][0]['score'] == 1
        json.dumps(report, allow_nan=False)
        assert len(h.phases[-1].people[0].alignment) == 6
        with h.render(im, -1) as rendered:
            assert rendered.height > im.height
        assert mesh.evidence(state, [BOX], {}, poses=[(xy+30, pose[0][1])]) is None

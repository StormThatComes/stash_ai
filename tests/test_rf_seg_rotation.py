from pathlib import Path

import numpy as np
from PIL import Image

from stash_ai.recognition import rf_workflow
from stash_ai.recognition.config import load
from stash_ai.recognition.pose_refinement_config import contract
from stash_ai.recognition.rf_instances import Proposal
from stash_ai.recognition.tune_editor import Settings
from tests.test_recognition_rf_workflow import mask, pipeline

BOXES = [[20, 10, 70, 90], [60, 10, 100, 90]]


def proposals(monkeypatch, *, split=True):
    calls = []

    def extract(workflow, image, roi):
        assert roi is None
        # The corner marker survives exact quarter turns in non-square frames.
        y, x = np.where(np.asarray(image)[:, :, 0] > 0)
        angle = {(0, 0): 0, (0, 159): 90, (159, 99): 180, (99, 0): 270}[x[0], y[0]]
        calls.append(angle)
        if not angle or not split:
            return [Proposal(1, np.rot90(mask(20, 100), angle // 90), .9)]
        return [Proposal(i, np.rot90(m, angle // 90), .95 if angle == 180 else .7,
                         np.rot90(m.astype(np.uint8)*247, angle // 90))
                for i, m in enumerate([mask(), mask(60, 100)], 1)]
    monkeypatch.setattr(rf_workflow, 'extract', extract)
    return calls


def frame():
    image = Image.new('RGB', (160, 100))
    image.putpixel((0, 0), (255, 0, 0))
    return image


def test_rotation_keeps_query_coordinates_and_replays_with_original_ids(monkeypatch):
    from stash_ai.recognition.rf_seg_rotation import oriented
    calls = proposals(monkeypatch)
    model = pipeline(rf_seg_rotation_retry=True, rf_local_retry=False, rf_rotation='off')
    with frame() as image:
        rows = model.predict(image, BOXES)[3]
        assert calls == [0, 90, 180, 270]
        assert [r['rf_seg_angle'] for r in rows] == [180, 180]
        assert all(r['mask_valid'] for r in rows)
        assert rows[0]['retry_budget']['used']['rf_seg_rotation'] == 3
        with model.mask_frame(image) as replay:
            current, _ = replay.predict_record(rows[0], [], [])
            original, _ = replay.predict_record(dict(rows[0], rf_seg_angle=0, rf_peers=[]), [], [])
        np.testing.assert_array_equal(current, mask())
        np.testing.assert_array_equal(original, mask(20, 100))
        np.testing.assert_array_equal(oriented(model, image, 90)[0].probability, mask()*247)


def test_no_split_no_replacement_and_budget_cap(monkeypatch):
    calls = proposals(monkeypatch, split=False)
    model = pipeline(rf_seg_rotation_retry=True, rf_local_retry=False,
                     rf_rotation='off', max_retry_jobs_per_cue=1)
    with frame() as image:
        rows = model.predict(image, BOXES)[3]
        assert calls == [0, 90]
        assert all('rf_seg_angle' not in r for r in rows)
        assert rows[0]['rf_pose']['seg_rotation']['limited']


def test_skip_healthy_pair_and_keep_old_contract():
    model = pipeline([(1, mask(), .95), (2, mask(60, 100), .95)],
                     rf_seg_rotation_retry=True, rf_rotation='off')
    with frame() as image:
        model.predict(image, BOXES)
        assert model.refined.segmenter.frames == 1
    assert 'rf_seg_rotation_retry' not in contract(pipeline().settings)
    assert contract(model.settings)['rf_seg_rotation_retry']
    editor = Settings(load(Path(__file__).resolve().parents[1] / 'facial_recognition.yml'))
    editor.edit('pose.mask.rf_seg_rotation_retry', 'true')
    assert editor.effective().data['sapiensid']['pose']['refinement']['rf_seg_rotation_retry']

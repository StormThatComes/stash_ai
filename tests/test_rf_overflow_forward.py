"""Preserve all query IDs (even outside the retry pool) in one overflow window."""
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from stash_ai.recognition.rfdetr_masks import RFDETRMasks
from tests.test_recognition_rf_workflow import pipeline, prediction, pose_points, mask


@pytest.mark.parametrize('change', ['same', 'pixels', 'budget', 'exception', 'full_hd'])
def test_forward_is_bounded_and_only_for_unchanged_pixels(change):
    torch = pytest.importorskip('torch')
    forwards = []
    first = pose_points()
    second = first + [50, 0]
    boxes = [[20, 10, 78, 90], [48, 10, 110, 90], [120, 10, 159, 90]]
    raw = prediction([first, second, first+[100,0]])
    raw[1][1] = 0

    def segment(tensor):
        forwards.append(tensor.shape)
        logits = torch.full((1, 3, 91), -10.)
        logits[0,:,1] = torch.tensor([4., 5., 3.])
        masks = torch.tensor(np.stack([mask(60,110), mask(), mask(120,159)]))[None]
        if change == 'full_hd':
            # 8 soft planes fit in 16 MiB, but the packed results need room too.
            logits = torch.cat([logits, logits[:, 2:].expand(-1,5,-1)], 1)
            masks = torch.cat([masks, masks[:, 2:].expand(-1,5,-1,-1)], 1)
            masks = torch.nn.functional.pad(masks, (0,1760,0,980))
        return dict(pred_logits=logits, pred_masks=torch.where(masks, 5., -5.))

    def predict(frames):
        view, bounds = frames[0]
        if len(bounds) == 3:
            return [raw]
        if change == 'pixels':
            image.putpixel((0,0), (12,34,56))
        if change == 'exception':
            raise ArithmeticError
        return [prediction(second)]

    flow = pipeline(pose=SimpleNamespace(batch_size=2, predict_many=predict),
                    rf_max_instances=2, mode='all', min_prompt_points=1)
    flow.refined.segmenter = RFDETRMasks(segment, 'cpu', 'fp32', .5, settings=flow.settings)
    if change == 'budget':
        flow.refined.queue_bytes = 16
    with Image.new('RGB',(1920,1080) if change == 'full_hd' else (160,100)) as image:
        if change == 'exception':
            with pytest.raises(ArithmeticError):
                flow.predict(image, boxes)
        else:
            rows = flow.predict(image, boxes)[3]
            assert [r.get('mask_instance') for r in rows] == [1,0,2]
            assert rows[1]['rf_mask_first_bypass']['pose_retry'] == 'recovered'
        assert not hasattr(image, '_rf_handoff')
        assert len(forwards) == (1 if change in ('same','exception','full_hd') else 2)
        assert not flow.refined.segmenter.probabilities
        assert flow.refined.segmenter.masks is None
        with flow.refined.segmenter.frame(image) as decoder:
            assert decoder.predict_instance(2) is not None
            assert set(decoder.probabilities) == (set(range(8)) if change=='full_hd' else {0,1,2})
        assert len(forwards) == (2 if change in ('same','exception','full_hd') else 3)

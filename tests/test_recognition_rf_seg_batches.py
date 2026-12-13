"""Deterministic RF segmentation forwards without model downloads."""
from contextlib import ExitStack
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from stash_ai.recognition import rf_seg_batch, rf_workflow
from stash_ai.recognition.rfdetr_masks import RFDETRMasks
from tests.test_recognition_rf_workflow import pipeline
from tests.test_recognition_pose_refinement import BOX
from tests.test_recognition_rf_batching import compare, PixelPose


class Network:
    def __init__(self):
        self.batches = []

    def __call__(self, x):
        import torch
        assert torch.is_inference_mode_enabled()
        self.batches.append(len(x))
        logits = torch.full((len(x), 5, 91), -10.)
        logits[:, :, 1] = torch.tensor([4., 3., 3., 1., -8.])
        masks = torch.full((len(x), 5, 10, 16), -4.)
        masks[:, 1, 1:9, 2:6] = 4.
        masks[:, 2, 1:9, 8:12] = 4.
        masks[:, 3, 5:, :4] = 4.
        # Distinguish frame ownership even within a mixed-size batch.
        masks[:, 2, :3, 8:] += x[:, 0, 0, 0, None, None]
        return dict(pred_logits=logits, pred_masks=masks)


def owner(soft=True):
    model = pipeline(pose=PixelPose(), rf_local_retry=False, rf_soft_masks=soft, rf_rotation='off')
    source = RFDETRMasks(Network(), 'cpu', 'fp32', .5, settings=model.settings)
    model.refined.segmenter = source
    return model, source


@pytest.mark.parametrize('soft', [True, False])
def test_segmentation_matches_scalar_proposals_with_empty_top_and_ties(soft):
    model, source = owner(soft)
    model.settings['rf_max_instances'] = 2
    with ExitStack() as stack:
        frames = [stack.enter_context(Image.new('RGB', size, color))
                  for size, color in [((160, 100), 'red'), ((111, 85), 'black')]]
        expected = [rf_workflow.extract(model, image, None) for image in frames]
        result = rf_seg_batch.forward(source, frames, 2)
        assert source.model.batches == [1, 1, 2]
        for actual, reference in zip(result, expected, strict=True):
            assert [item.query for item in actual] == [1, 2]
            for a, b in zip(actual, reference, strict=True):
                assert a.query == b.query and a.score == b.score
                np.testing.assert_array_equal(a.mask, b.mask)
                np.testing.assert_array_equal(a.probability, b.probability)
        assert source.size is source.masks is None


def test_workflow_uses_real_segmentation_batches_and_preserves_pose_order():
    model, source = owner()
    model.refined.frame_batch_size = 2
    scalar, _ = owner()
    with ExitStack() as stack:
        frames = [(stack.enter_context(Image.new('RGB', (160, 100), color)), [BOX])
                  for color in ('red', 'black', 'blue', 'green', 'white')]
        expected = [scalar.predict(*frame) for frame in frames]
        actual = model.predict_many(frames)
        assert source.model.batches == [2, 2, 1]
        for a, b in zip(actual, expected, strict=True):
            compare(a, b)
        assert not any(hasattr(image, '_rf_state') for image, _ in frames)


def test_failed_forward_has_no_partial_results_and_oom_shrinks_later_windows(monkeypatch):
    import torch
    model, source = owner()
    source.device = 'cuda'
    attempts = []
    def forward(segmenter, images, limit):
        attempts.append(len(images))
        if len(images) > 2:
            raise torch.cuda.OutOfMemoryError('simulated batch pressure')
        return [[i] for i in images]
    monkeypatch.setattr(rf_seg_batch, 'forward', forward)
    states = [SimpleNamespace(image=i, workflow=model, settings=model.settings) for i in range(4)]
    for _ in range(2):
        rf_seg_batch.prime(states)
        assert [s.initial_pool for s in states] == [[0], [1], [2], [3]]
    assert attempts == [4, 2, 2, 2, 2]


def test_malformed_batch_releases_workflow_state():
    import torch
    model, source = owner()
    source.model = lambda batch: dict(pred_logits=torch.zeros(1, 1, 91), pred_masks=torch.zeros(1, 1, 20, 20))
    with Image.new('RGB', (160, 100)) as a, Image.new('RGB', (160, 100)) as b:
        with pytest.raises(ValueError, match='malformed masks'):
            model.predict_many([(a, [BOX]), (b, [BOX])])
        assert not hasattr(a, '_rf_state') and not hasattr(b, '_rf_state')

@pytest.mark.parametrize('key', ['pmpose_segmenter', 'pose_segmenter'])
def test_resident_segmenter_batches_and_discards_failed_model(key):
    import torch
    from stash_ai.recognition import resident_models
    from stash_ai.recognition.config import defaults
    model, source = owner()
    config = SimpleNamespace(data=defaults())
    config.data['execution']['gpu_model_policy'] = 'sequential'
    with resident_models.scope(config), Image.new('RGB', (160, 100)) as a, Image.new('RGB', (160, 100)) as b:
        stage = resident_models.Stage(key, lambda: source, 'cpu')
        model.refined.segmenter = stage
        assert stage.model is None
        try:
            model.predict_many([(a, [BOX]), (b, [BOX])])
            assert source.model.batches == [2]
            source.model = lambda batch: dict(pred_logits=torch.zeros(1,1,91), pred_masks=torch.zeros(1,1,4,4))
            with pytest.raises(ValueError, match='malformed masks'):
                model.predict_many([(a, [BOX]), (b, [BOX])])
            assert stage.failed
        finally:
            stage.close()
        assert stage.model is None

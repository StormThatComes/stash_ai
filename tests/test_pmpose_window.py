from contextlib import ExitStack
from types import SimpleNamespace
import pytest
from PIL import Image

from stash_ai.recognition.config import defaults
from stash_ai.recognition.pose_window import frames
from stash_ai.recognition.sapiensid_backend import SapiensIDFaces
from tests.test_recognition_rf_batching import compare
from tests.test_recognition_rf_seg_batches import owner
from tests.test_recognition_pose_refinement import BOX


def configuration():
    config = SimpleNamespace(data=defaults())
    pose = config.data['sapiensid']['pose']
    pose.update(backend='pmpose', batch_size=2, pmpose_batch_size=4)
    pose['refinement'].update(enabled=True, bidirectional_prompts=False)
    return config


def test_only_independent_pmpose_inputs_expand_lookahead():
    adapter = object.__new__(SapiensIDFaces)
    adapter.config = configuration()
    pose = adapter.config.data['sapiensid']['pose']
    assert adapter.pose_window == 4
    pose['pmpose_batch_size'] = 32
    assert adapter.pose_window == 16
    pose['refinement']['bidirectional_prompts'] = True
    assert adapter.pose_window == 2
    pose.update(backend='sapiens')
    pose['refinement']['bidirectional_prompts'] = False
    assert adapter.pose_window == 2
    assert frames(None, 3) == 3


@pytest.mark.parametrize('limited', [True, False])
def test_sparse_poses_fill_batch_without_growing_segmenter_or_reordering(limited):
    model, source = owner()
    model.config = configuration()
    model.refined.frame_batch_size = 2
    model.refined.pose.batch_size = 4
    if limited:
        model.refined.queue_bytes = 1
    scalar, _ = owner()
    with ExitStack() as stack:
        inputs = [(stack.enter_context(Image.new('RGB', (160, 100), color)), [BOX])
                  for color in ('red', 'black', 'blue', 'green', 'white')]
        expected = [scalar.predict(*item) for item in inputs]
        actual = model.predict_many(inputs)
        assert source.model.batches == ([1]*5 if limited else [2, 2, 1])
        assert model.refined.pose.calls == ([('first', 1)]*5 if limited else [('first', 4), ('first', 1)])
        for row, reference in zip(actual, expected, strict=True):
            compare(row, reference)

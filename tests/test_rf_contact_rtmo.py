from types import SimpleNamespace
import numpy as np
from PIL import Image
from stash_ai.recognition.rf_contact_rtmo import anchors, views
from tests.test_recognition_rf_workflow import pipeline
from stash_ai.recognition.rf_workflow import Frame


def test_partial_leg_and_ambiguous_peers():
    mask = np.ones((100, 120), bool)
    xy = np.full((2, 17, 2), -1., dtype=np.float32)
    own = xy[0, 5:8]
    own[:] = [[10, 10], [24, 10], [20, 25]]
    xy[1, 13] = [80, 50]
    xy[1, 15] = [82, 88]
    def pick(x):
        return anchors(mask, x, np.ones(x.shape[:2]), [.95]*len(x), own, 5)
    assert pick(xy)[1].tolist() == [[80, 50], [82, 88]]
    assert pick(xy[[0, 1, 1]]) is None
    mask[60:82] = False
    assert pick(xy) is None
    assert pick(xy[[0, 0]]) is None


def test_rtmo_is_lazy_budgeted_and_shared():
    import torch
    model = pipeline(rf_contact_rtmo=True, max_retry_jobs_per_cue=4)
    calls = []
    class Fake:
        def predict(self, im, **kwargs):
            calls.append(im.size)
            return [SimpleNamespace(keypoints=SimpleNamespace(xy=torch.zeros(1,17,2),
                conf=torch.ones(1,17)), boxes=SimpleNamespace(conf=torch.ones(1)))]
    model.contact_rtmo = Fake()
    with Image.new('RGB', (71, 34)) as im:
        state = Frame(model, im, [])
        assert len(views(state)) == 2
        assert views(state)[1][1][0, 0].tolist() == [70, 33]
        assert len(calls) == 2

from types import SimpleNamespace
import numpy as np
import pytest
from stash_ai.recognition import rf_contact_parts as parts
from stash_ai.recognition.rf_workflow import Frame
from tests.test_recognition_rf_workflow import pipeline
from tests.test_rf_seg_rotation import frame


def test_repeated_regions_are_soft_pair_evidence():
    labels = np.zeros((100, 160), np.uint8)
    for x, label in ((10, 5), (40, 9), (70, 19)):
        labels[70:80, x:x+10] = label
    labels[10:20, 10:20] = labels[10:20, 75:85] = 3
    mask = labels > 0
    saved = mask.copy()
    assert parts.regions(mask, labels) == dict(heads=2, feet=3)
    assert parts.penalty(mask, labels) == 2
    assert parts.penalty(mask & (np.arange(160)<60), labels) == 0
    np.testing.assert_array_equal(saved, mask)


def test_one_segmentation_per_frame_and_budget():
    model = pipeline(max_retry_jobs_per_cue=1)
    calls = []
    model.contact_parts = SimpleNamespace(predict=lambda im: calls.append(im.size) or np.ones((100, 160)))
    with frame() as image:
        state = Frame(model, image, [])
        assert parts.labels(state) is parts.labels(state)
        assert parts.labels(Frame(model, image, [])) is None
        assert calls == [(160, 100)]


def test_pinned_asset_validation(tmp_path):
    root = tmp_path / 'sapiens2_seg' / parts.REVISION
    root.mkdir(parents=True)
    (root/'config.json').write_text('{}')
    with pytest.raises(ValueError, match='Invalid Sapiens2'):
        parts.assets(SimpleNamespace(model_dir=tmp_path))

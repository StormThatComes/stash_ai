import numpy as np
import pytest
from stash_ai.recognition.rf_parts_limbs import extras, alignment, CLASSES, SEGMENTS


@pytest.mark.parametrize('limb,kind', list(zip(SEGMENTS, CLASSES)))
def test_anchor_and_repeat_per_side_on_downscaled_map(limb, kind):
    xy = np.zeros((17, 2))
    valid = np.zeros(17, bool)
    xy[list(limb)] = [[40, 20], [40, 82]]
    valid[list(limb)] = True
    mask = np.ones((100, 160), bool)
    labels = np.zeros((50, 80), np.uint8)
    labels[10:41, 15:26] = labels[10:41, 56:67] = kind
    assert alignment(labels, xy, (160, 100), valid) == 1
    assert extras(mask, labels, xy, valid)[0]['point'][0] > 110
    # The other measured limb explains the repeated label.
    other = [k for k in range(17) if not valid[k]][:2]
    xy[other] = [[120, 30], [120, 66]]
    valid[other] = True
    assert not extras(mask, labels, xy, valid)
    labels[:] = 13
    assert alignment(labels, xy, (160, 100), valid) is None
    assert not extras(mask, labels, xy, valid)

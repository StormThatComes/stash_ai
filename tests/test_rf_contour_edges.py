import numpy as np
from PIL import Image

from stash_ai.recognition.rf_contour_edges import support
from tests.test_rf_negative_mask import mask, BOTH


def test_rgb_seam_support_and_consistent_displacement():
    pixels = np.zeros((100, 160, 3), np.uint8)
    pixels[:, :60, 0] = 220
    pixels[:, 60:, 1] = 110
    with Image.fromarray(pixels) as im:
        exact = support(im, BOTH[1], mask())
        assert not exact['conflict'] and exact['alignment'] > .95
        assert support(im, BOTH[1], mask(20,65))['conflict']
        assert support(im, BOTH[1], mask(20,56))['conflict']
        assert support(im, mask() | mask(72, 90), mask()) is None


def test_flat_and_short_seams_abstain():
    with Image.new('RGB', (160,100)) as im:
        assert support(im, BOTH[1], mask()) is None
        assert support(im, mask(), mask()) is None

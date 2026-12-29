"""Sparse CPU edge profiles must preserve every diagnostic and retained tile."""
import numpy as np
import pytest

from stash_ai.recognition import blur_quality, split_blur


@pytest.mark.parametrize('shape', [(3, 117, 129), (1, 257, 150), (2, 15, 16)])
def test_sparse_profiles_are_bitwise_equal_to_dense(monkeypatch, shape):
    rng = np.random.default_rng(42)
    pixels = rng.uniform(0, 255, shape).astype('f4')[:, :, ::-1]
    pixels[0, :, :shape[2]//2] = 60.
    mask = np.ones(shape, bool)
    mask[-1, :, :shape[2]//3] = False
    pixels[0, 0, 0] = np.nan
    smooth = blur_quality._smooth(np.nan_to_num(pixels))
    support = blur_quality._interior(mask.astype('f4'))

    def run(compact):
        monkeypatch.setattr(split_blur, '_compact', lambda x: compact)
        tiles = []
        raw = split_blur.estimate(smooth, [(support, 0.)]*4, support.any(axis=(1, 2)), np, retain_tiles=tiles)
        return [raw, blur_quality.batch(pixels, mask), *(x for group in tiles for x in group)]

    for dense, sparse in zip(run(False), run(True), strict=True):
        assert (dense.shape, dense.dtype, dense.tobytes()) == (sparse.shape, sparse.dtype, sparse.tobytes())


def test_empty_and_sparse_supported_pixels_skip_dense_work():
    selected = np.zeros((2, 130, 110), bool)
    assert split_blur._compact(selected)
    selected[:, 0, 0] = True
    assert split_blur._compact(selected)
    assert not split_blur._compact(~selected)
    assert not split_blur._compact(selected[:, :2, :3])

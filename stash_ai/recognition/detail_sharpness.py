"""Isotropic multiscale detail loss on spatially independent foreground tiles."""
import numpy as np

METHOD = 'multiscale-gradient-detail-v1'


def gradients(values):
    from .blur_quality import _smooth
    # A 3-tap separable binomial at the fine scale, then two 5-tap
    # convolutions at the coarse scale (sigma ~0.71 and ~1.58 pixels).
    fine = (values[:, :, :-2] + 2*values[:, :, 1:-1] + values[:, :, 2:]) * .25
    fine = (fine[:, :-2] + 2*fine[:, 1:-1] + fine[:, 2:]) * .25
    coarse = _smooth(_smooth(fine))
    for image, trim in ((fine, 5), (coarse, 1)):
        dx = (image[:, 1:-1, 2:] - image[:, 1:-1, :-2]) * .5
        dy = (image[:, 2:, 1:-1] - image[:, :-2, 1:-1]) * .5
        yield (dx*dx + dy*dy)[:, trim:-trim, trim:-trim]


def _noise_gains():
    impulse = np.zeros((1, 41, 41))
    impulse[0, 20, 20] = 1
    return tuple(float(energy.sum()) for energy in gradients(impulse))


def measure(values, weight, count, noise_power, xp):
    from .blur_quality import _pool
    from .split_blur import median
    energies = [(_pool(energy * weight) / count.clip(1, None) - gain * noise_power).clip(0, None)
                for energy, gain in zip(gradients(values), GAINS)]
    fine, coarse = energies
    valid = (count >= 32) & (fine > 2 + 3*GAINS[0]*noise_power)
    ratios = (1 - coarse / fine.clip(1e-8, None)).clip(0, 1)
    tiles = valid.sum(axis=1)
    score = median(ratios, valid, xp)
    return xp.stack((xp.where(tiles >= 2, score*100, -1.), tiles*1.), axis=1)


GAINS = _noise_gains()

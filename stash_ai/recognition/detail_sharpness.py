"""Isotropic and directional reblur on the same supported foreground tiles."""
import math
import numpy as np

METHOD = 'multiscale-gradient-detail-v2-directional'
# Unit gradient normals (x, y). The angles describe brightness changes.
AXES = ((0, 1, 0), (45, 1, 1), (90, 0, 1), (135, -1, 1))


def _kernel(step):
    sigma = 1.41 / step
    radius = math.ceil(3 * sigma)
    weights = [math.exp(-.5 * (i / sigma)**2) for i in range(-radius, radius+1)]
    total = sum(weights)
    return tuple(w / total for w in weights)


KERNELS = tuple(_kernel(math.hypot(x, y)) for _, x, y in AXES)


def _fine(values):
    # Separable 3-tap binomial filter (sigma ~0.71 pixels).
    fine = (values[:, :, :-2] + 2*values[:, :, 1:-1] + values[:, :, 2:]) * .25
    fine = (fine[:, :-2] + 2*fine[:, 1:-1] + fine[:, 2:]) * .25
    return fine


def _isotropic(fine):
    from .blur_quality import _smooth
    coarse = _smooth(_smooth(fine))
    for image, trim in ((fine, 5), (coarse, 1)):
        dx = (image[:, 1:-1, 2:] - image[:, 1:-1, :-2]) * .5
        dy = (image[:, 2:, 1:-1] - image[:, :-2, 1:-1]) * .5
        yield (dx*dx + dy*dy)[:, trim:-trim, trim:-trim]


def _directions(fine):
    from .blur_quality import _line
    dx = (fine[:, 1:-1, 2:] - fine[:, 1:-1, :-2]) * .5
    dy = (fine[:, 2:, 1:-1] - fine[:, :-2, 1:-1]) * .5
    for (_, x, y), kernel in zip(AXES, KERNELS):
        gradient = (x*dx + y*dy) / math.hypot(x, y)
        smoothed = _line(gradient, kernel, y, x)
        trim = 5 - len(kernel)//2
        if trim:
            smoothed = smoothed[:, trim:-trim, trim:-trim]
        yield gradient[:, 5:-5, 5:-5]**2, smoothed**2


def _noise_gains():
    impulse = np.zeros((1, 41, 41))
    impulse[0, 20, 20] = 1
    fine = _fine(impulse)
    return (tuple(float(e.sum()) for e in _isotropic(fine)),
            tuple((float(a.sum()), float(b.sum())) for a, b in _directions(fine)))


def measure(values, weight, count, noise_power, xp):
    from .blur_quality import _pool
    from .split_blur import median
    fine_input = _fine(values)
    energies = [(_pool(energy * weight) / count.clip(1, None) - gain * noise_power).clip(0, None)
                for energy, gain in zip(_isotropic(fine_input), GAINS)]
    fine, coarse = energies
    valid = (count >= 32) & (fine > 2 + 3*GAINS[0]*noise_power)
    ratios = (1 - coarse / fine.clip(1e-8, None)).clip(0, 1)
    tiles = valid.sum(axis=1)
    score = median(ratios, valid, xp)
    summaries = [xp.where(tiles >= 2, score*100, -1.), tiles*1.]
    best = count[:, 0]*0 + float('inf')
    best_angle, best_tiles = tiles*0, tiles*0
    for (angle, _, _), gradients, gains in zip(AXES, _directions(fine_input), DIRECTION_GAINS):
        base, blurred = [(_pool(e * weight) / count.clip(1, None) - gain * noise_power).clip(0, None)
                         for e, gain in zip(gradients, gains)]
        valid = (count >= 32) & (base > 1 + 3*gains[0]*noise_power)
        ratios = (1 - blurred / base.clip(1e-8, None)).clip(0, 1)
        tiles = valid.sum(axis=1)
        typical = median(ratios, valid, xp)
        # With exactly two tiles, both must fall below the floor to reject.
        higher = xp.amax(xp.where(valid, ratios, 0.), axis=1)
        typical = xp.where(tiles == 2, higher, typical)
        better = (tiles >= 2) & (typical < best)
        best = xp.where(better, typical, best)
        best_angle = xp.where(better, angle, best_angle)
        best_tiles = xp.where(better, tiles, best_tiles)
    # A constant gradient or energy entering from a neighbouring tile can
    # leave the weakest direction with no positive loss after clipping.
    # Keep its tile count for diagnostics without substituting a sharper axis.
    measured = (best_tiles >= 2) & (best > 0)
    summaries.extend((xp.where(measured, best*100, -1.), best_angle, best_tiles))
    return xp.stack(summaries, axis=1)


GAINS, DIRECTION_GAINS = _noise_gains()

"""Edge-spread covariance proxy, shared by NumPy and Torch.

Only isolated, monotonic edges with four supported normal directions participate.
Fit a common isotropic spread plus a directional spread. The result is a blur
proxy, not a lens diagnosis; irregular motion and structured textures can remain
ambiguous. All samples stay inside the existing 15x15 foreground footprint.
"""
import math
import numpy as np

DIRECTIONS = ((0, 1), (1, 0), (1, 1), (1, -1))
MIN_EDGES = 8
MIN_TILES = 2
MAX_RESIDUAL = .3

METHOD = 'edge-spread-covariance-v3-spatial-stability'
EQUAL_SPAN_METHOD = 'edge-spread-covariance-v2-equal-span'
MAX_TILE_RANGE = 15.
LEGACY_METHOD = 'edge-spread-covariance-v1'
REASONS = ('estimated', 'input_too_small', 'no_foreground_interior',
           'insufficient_edge_support', 'invalid_spread', 'inconsistent_edge_widths', 'unstable_spatial_fit')


def unavailable(zeros, reason, xp):
    return xp.stack((zeros, zeros, zeros, zeros+reason, zeros-1, *([zeros]*8), *([zeros-1]*4)), axis=1)


def profile_taps(dy, dx):
    """Nonzero bilinear weights for one point of an edge profile."""
    y, x = math.floor(dy), math.floor(dx)
    fy, fx = dy-y, dx-x
    taps = ((y, x, (1-fy)*(1-fx)), (y, x+1, (1-fy)*fx),
            (y+1, x, fy*(1-fx)), (y+1, x+1, fy*fx))
    return [(yy, xx, w) for yy, xx, w in taps if w]


PROFILES = tuple(tuple(profile_taps(dy*k/math.hypot(dx, dy), dx*k/math.hypot(dx, dy))
                       for k in range(-5, 6)) for dy, dx in DIRECTIONS)


def _ordered(values, valid, xp):
    masked = xp.where(valid, values, float('inf'))
    return np.sort(masked, axis=1) if xp is np else masked.sort(dim=1).values


def _at(ordered, index, xp):
    index = index.clip(0, ordered.shape[1]-1)[:, None]
    return np.take_along_axis(ordered, index, axis=1) if xp is np else ordered.gather(1, index)


def median(values, valid, xp):
    ordered = _ordered(values, valid, xp)
    count = valid.sum(axis=1)
    return ((_at(ordered, (count-1)//2, xp) + _at(ordered, count//2, xp)) * .5)[:, 0]


def _jackknife(values, valid, xp):
    """Median plus all spatial omissions from a single sort per direction."""
    ordered = _ordered(values, valid, xp)
    n = valid.sum(axis=1)
    full = (_at(ordered, (n-1)//2, xp) + _at(ordered, n//2, xp)) * .5
    def remaining(k):
        middle = _at(ordered, k, xp)
        return xp.where(values <= middle, _at(ordered, k+1, xp), middle)
    omitted = (remaining((n-2)//2) + remaining((n-1)//2)) * .5
    return xp.concatenate((full, xp.where(valid, omitted, full)), axis=1)


def _fits(spreads, xp):
    xx, yy, plus, minus = spreads
    mean = (xx+yy)*.5
    cross = (plus-minus)*.5
    radius = (((xx-yy)*.5)**2+cross**2)**.5
    minor = mean-radius
    residual = abs((plus+minus)*.5-mean)/mean.clip(.01, None)
    focus = 100/(1+(minor-4/3).clip(0, None)/3)
    motion = 100/(1+2*radius/6)
    return minor, residual, focus, motion


def _compact(selected):
    # Gathering many scattered pixels costs more than dense sliced arithmetic.
    return selected.size >= 4096 and np.count_nonzero(selected) * 8 < selected.size


def estimate(smooth, regions, has_support, xp, *, retain_tiles=None):
    from .blur_quality import _pool
    # Smooth already excludes two source pixels per side. Centers retain the
    # original radius-seven footprint; profiles extend at most five more pixels.
    height, width = smooth.shape[-2:]
    def shifted(dy, dx):
        return smooth[:, 5+dy:height-5+dy, 5+dx:width-5+dx]
    gx = (shifted(0, 1)-shifted(0, -1))*.5
    gy = (shifted(1, 0)-shifted(-1, 0))*.5
    magnitude = (gx*gx+gy*gy)**.5
    spreads, counts, tiles = [], [], []
    for (dy, dx), taps, (support, noise) in zip(DIRECTIONS, PROFILES, regions, strict=True):
        step = math.hypot(dx, dy)
        derivative = (gx*dx+gy*dy)/step
        # Diverse edge normals prevent sharp stripes from looking like motion.
        selected = support & (abs(derivative) >= .924*magnitude) & (magnitude > 1.)
        # Skip profile interpolation outside the edge candidates on CPU.
        # Keep the original lattice and pooling order for exact tile statistics.
        compact = xp is np and _compact(selected)
        if compact:
            positions = np.nonzero(selected)
            batch, row, col = positions
            centers = ((batch*height + row+5)*width + col+5)
            pixels = smooth.ravel()
            profile = [sum(w*pixels[centers+y*width+x] for y, x, w in point) for point in taps]
        else:
            profile = [sum(w*shifted(y, x) for y, x, w in point) for point in taps]
        jumps = [profile[i+1]-profile[i] for i in range(10)]
        total = abs(profile[-1]-profile[0])
        variation = sum(abs(jump) for jump in jumps)
        peak = abs(profile[6]-profile[4])/2
        # A monotonic edge must peak at the center. Reject texture oscillations,
        # compression ringing, and displaced responses from nearby boundaries.
        accepted = (variation <= total*1.1) & (total > 8.) & (peak > 1.)
        for i in range(1, 10):
            accepted = accepted & (abs(profile[i+1]-profile[i-1])/2 <= peak*1.05)
        # Equivalent Gaussian edge width from contrast / central derivative.
        variance = (total/peak.clip(.01, None))**2/(2*math.pi)
        # Local noise is measured on the same tiles by the legacy estimator.
        if compact:
            selected[positions] = accepted

            def expand(values):
                dense = np.zeros(selected.shape, dtype=values.dtype)
                dense[positions] = values
                return dense

            peak, variance = expand(peak), expand(variance)
        else:
            selected = selected & accepted
        weights = selected*1.
        n = _pool(weights)
        signal = _pool(peak*weights)/n.clip(1, None)
        tile_valid = (n >= 2) & (signal > 3*noise+.5)
        local = _pool(variance*weights)/n.clip(1, None)
        if retain_tiles is not None:
            retain_tiles.append((selected, tile_valid, local))
        spreads.append(_jackknife(local, tile_valid, xp))
        counts.append((n*tile_valid).sum(axis=1))
        tiles.append(tile_valid.sum(axis=1))
    finite = xp.isfinite(xp.stack(spreads, axis=1)).all(axis=1)
    spreads = [xp.where(xp.isfinite(s), s, 0.) for s in spreads]
    minor, residual, focus, motion = _fits(spreads, xp)
    count = xp.stack(counts, axis=1)
    tile = xp.stack(tiles, axis=1)
    enough = (count >= MIN_EDGES).all(axis=1) & (tile >= MIN_TILES).all(axis=1)
    fit = finite & (minor >= .5) & (residual < MAX_RESIDUAL)
    limits = []
    stable = fit.all(axis=1)
    for scores in (focus, motion):
        low, high = xp.amin(scores, axis=1), xp.amax(scores, axis=1)
        stable = stable & (high-low <= MAX_TILE_RANGE)
        limits.extend(xp.where(enough & fit.all(axis=1), v, -1.) for v in (low, high))
    reason = xp.where(~enough | ~finite[:, 0], 3., xp.where(minor[:, 0] < .5, 4.,
                      xp.where(residual[:, 0] >= MAX_RESIDUAL, 5., xp.where(stable, 0., 6.))))
    reason = xp.where(has_support, reason, 2.)
    good = reason == 0
    confidence = xp.where(good, (1-residual[:, 0]).clip(0, 1), 0.)
    summary = xp.stack((xp.where(good, focus[:, 0], 0.), xp.where(good, motion[:, 0], 0.),
                        confidence, reason, xp.where(finite[:, 0], residual[:, 0], -1.)), axis=1)
    return xp.concatenate((summary, count, tile*1., xp.stack(limits, axis=1)), axis=1)

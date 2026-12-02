"""Diagnostic edge-spread measurements on sparsely supported encoder faces."""
import base64
from io import BytesIO

import numpy as np
from PIL import Image

from . import blur_quality as blur
from .split_blur import MIN_EDGES, MIN_TILES, PROFILES, REASONS, estimate

METHOD = 'face-directional-footprint-v1'
ANGLES = (0, 90, 45, 135)
# Symmetric covariance projected onto each of the four sampled normals.
DESIGN = np.array([[1., 0., 0.], [0., 0., 1.], [.5, 1., .5], [.5, -1., .5]])
EDGE_COLORS = ('#ff595e', '#38bdf8', '#ffca3a', '#8ac926')


def _footprint(profile):
    offsets = {(y, x) for point in profile for y, x, _ in point}
    offsets.update(((-1, 0), (1, 0), (0, 1), (0, -1)))
    return sorted(offsets)


FOOTPRINTS = tuple(_footprint(profile) for profile in PROFILES)


def _regions(mask, values):
    # Every profile sample reads smoothed 5x5 neighborhoods. Selecting the
    # edge orientation also reads the four axis neighbors of the center.
    smooth_mask = blur._interior(mask.astype(np.float32), radius=2)
    height, width = smooth_mask.shape[1:]
    highpass = blur._highpass(values)
    regions = []
    for offsets in FOOTPRINTS:
        support = np.logical_and.reduce([smooth_mask[:, 5+y:height-5+y, 5+x:width-5+x]
                                         for y, x in offsets])
        weight = support.astype(np.float32)
        noise = blur._tile_noise(highpass, weight, blur._pool(weight).clip(1, None))
        regions.append((support, noise))
    return regions


def _three_directions(tiles, directions):
    # Three normals determine three coefficients exactly. Estimate sensitivity
    # to the choice of evidence by holding out one spatial tile at a time.
    valid = np.stack([tiles[i][1][0] for i in directions])
    widths = np.stack([tiles[i][2][0] for i in directions])
    occupied = np.flatnonzero(valid.any(axis=0))
    scores = []
    for omitted in [None, *occupied]:
        keep = valid.copy()
        if omitted is not None:
            keep[:, omitted] = False
        if not keep.any(axis=1).all():
            return None
        spread = blur._quartile(widths, keep, np)
        xx, cross, yy = np.linalg.solve(DESIGN[directions], spread)
        minor, major = np.linalg.eigvalsh([[xx, cross], [cross, yy]])
        if minor < .5:
            return None
        scores.append((100/(1+max(0., minor-4/3)/3), 100/(1+(major-minor)/6)))
    focus, motion = np.array(scores).T
    return dict(angles=[ANGLES[i] for i in directions], tiles=len(occupied),
                focus_range=[float(focus.min()), float(focus.max())],
                motion_range=[float(motion.min()), float(motion.max())])


def _preview(mask, tiles):
    # Store analytical geometry, including for crops retained only on demand.
    indices = mask.astype(np.uint8)
    interior = indices[blur.RADIUS:-blur.RADIUS, blur.RADIUS:-blur.RADIUS]
    height, width = interior.shape
    columns = (width+blur.TILE-1)//blur.TILE
    for direction, (selected, valid, _) in enumerate(tiles):
        accepted = valid.reshape(-1, columns).repeat(blur.TILE, 0).repeat(blur.TILE, 1)
        interior[selected[0] & accepted[:height, :width]] = 2+direction
    palette = [0, 0, 0, 78, 78, 78]
    for color in EDGE_COLORS:
        palette.extend(bytes.fromhex(color[1:]))
    with Image.fromarray(indices) as image, BytesIO() as output:
        image.putpalette(palette)
        image.save(output, format='PNG', bits=4)
        return base64.b64encode(output.getvalue()).decode('ascii')


def measure(gray, mask):
    """Retry one aligned 112px face. Keep all results outside admission fields."""
    finite = np.isfinite(gray)
    values = np.where(finite, gray, 0.).astype(np.float32)
    mask = mask & finite
    regions = _regions(mask[None], values[None])
    tiles = []
    supported = np.array([any(support.any() for support, _ in regions)])
    row = estimate(blur._smooth(values[None]), regions, supported, np, retain_tiles=tiles)[0]
    focus, motion, confidence, reason, residual = row[:5]
    counts = row[5:9].astype(int)
    tile_counts = row[9:].astype(int)
    result = dict(method=METHOD, reason=REASONS[int(reason)], edge_counts=counts.tolist(),
                  tile_counts=tile_counts.tolist(), fit_residual=float(residual) if residual >= 0 else None,
                  focus_sharpness=float(focus) if confidence else None,
                  motion_sharpness=float(motion) if confidence else None,
                  preview_png=_preview(mask, tiles))
    directions = np.flatnonzero((counts >= MIN_EDGES) & (tile_counts >= MIN_TILES))
    if len(directions) == 3:
        result['three_directions'] = _three_directions(tiles, directions)
    return result


def retain_retries(records, inputs, projected):
    failed = [i for i, record in enumerate(records)
              if record['sharpness_split_reason'] in ('insufficient_edge_support', 'no_foreground_interior')]
    for record in records:
        # A scan can replace preliminary ellipse evidence with FaceOcc evidence.
        record['face_edge_retry'] = None
    if not failed:
        return
    if isinstance(projected, np.ndarray):
        masks = projected[failed]
    elif projected.device.type == 'cpu':
        masks = projected[failed].numpy()
    else:
        # RGB is already on the host. Transfer 1,568 bytes per failed mask.
        import torch
        parts = projected[failed].reshape(len(failed), 112, 14, 8)
        weights = torch.tensor([1 << i for i in range(8)], dtype=torch.uint8, device=parts.device)
        packed = (parts*weights).sum(dim=-1).to(torch.uint8).cpu().numpy()
        masks = np.unpackbits(packed, axis=-1, bitorder='little').astype(bool)
    for index, mask in zip(failed, masks, strict=True):
        records[index]['face_edge_retry'] = measure(inputs[index][0], mask)

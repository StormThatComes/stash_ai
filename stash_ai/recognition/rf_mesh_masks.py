"""Full-frame RF inputs for SAM 3D Body, ordered like the requested fit."""
import numpy as np

from .mask_cleanup import inside


def enabled(state):
    return (state.settings.get('rf_contact_mesh_mask_conditioning', False)
            and not state.settings.get('rf_contact_mesh_anny'))


def for_people(state, owner, mask, slots):
    """Use the current candidate and resolve measured peers through the detector indices."""
    if not enabled(state):
        return None
    planes = []
    for slot in slots:
        if slot == owner:
            planes.append(mask)
        elif slot is None:  # RTMO supplied a pose without an assigned RF instance.
            return None
        else:
            peer = getattr(state, 'matches', {}).get(state.indices[slot])
            if peer is None:
                return None
            planes.append(peer.mask)
    return planes


def consensus(a, b):
    """Do not feed disputed pixels from either side of a ranking tie to the judge."""
    masks = []
    for first, second in zip(a.proposals, b.proposals, strict=True):
        common = first.mask & second.mask
        if common.sum() < .5 * max(first.mask.sum(), second.mask.sum()):
            return None
        masks.append(common)
    return masks


def prepare(size, boxes, masks, poses):
    """Meta assigns every supplied mask confidence one, so fall back as a whole."""
    if masks is None or len(masks) != len(boxes):
        return None, 'missing_mask'
    width, height = size
    if any(not isinstance(m, np.ndarray) or m.dtype != bool or m.shape != (height, width)
           for m in masks):
        return None, 'invalid_mask'
    if len(masks) == 2 and np.array_equal(*masks):
        return None, 'duplicate_mask'
    planes = np.zeros((len(boxes), height, width), dtype=np.uint8)
    for plane, box, mask in zip(planes, boxes, masks, strict=True):
        x, y = np.clip(np.floor(box[:2]).astype(int), 0, size)
        r, b = np.clip(np.ceil(box[2:]).astype(int), 0, size)
        plane[y:b, x:r] = mask[y:b, x:r]
    if len(planes) == 2:
        shared = planes[0] & planes[1]
        areas = planes.sum(axis=(1, 2))
        planes -= shared
        if shared.sum() > .70 * areas.min():
            return None, 'ambiguous_masks'
    for i, plane in enumerate(planes):
        if np.count_nonzero(plane) < 32:
            return None, 'small_mask'
        if poses is not None:
            xy, valid = poses[i]
            points = xy[valid]
            if inside(plane, points).sum() < max(3, .45 * len(points)):
                return None, 'unanchored_mask'
    return planes, 'rf'

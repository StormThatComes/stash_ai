"""Protect current measurements corroborated on the same continuous shot."""
import numpy as np

from .limb_ownership import PARENT
from .mask_cleanup import inside


def measure(state, prediction, temporal):
    from .prompt_recovery import eligible
    from .rf_rotation import temporal_support

    if temporal[1] is None:
        return
    valid = eligible(*prediction, state.bounds, state.settings)[0]
    for i in sorted(state.active):
        xy = prediction[0][i]
        confirmed = temporal_support(*temporal, i, xy, valid[i])
        segments = []
        for child in confirmed:
            parent = PARENT[child]
            if valid[i, parent] and np.linalg.norm(xy[parent]-xy[child]) >= 5:
                segments.append(dict(joint=child, points=xy[[parent, child]].tolist()))
        if segments:
            state.trace[i]['temporal_segments'] = segments


def lost(trace, old, new, origin=0, offset=0, rival=None):
    """Require a substantial loss of previously supported bone, allowing for border jitter."""
    for segment in trace.get('temporal_segments', ()):
        samples = np.linspace(*segment['points'], 9)
        before = inside(old, samples-origin)
        if before.sum() < 7:
            continue
        after = inside(new, samples-offset)
        if rival is not None:
            peer, shift = rival
            after &= ~inside(peer, samples-shift)
        if (before & ~after).sum() >= 4:
            return True
    return False


def loses_owner(previous, revised, replaced):
    from .rf_limb_guard import _masks

    if not any(previous[i].get('rf_pose', {}).get('temporal_segments') for i in replaced):
        return False
    if not all(r.get('overlap_mask') for r in revised):
        return True
    masks = list(_masks(revised))
    for slot, i in enumerate(replaced):
        record = previous[i]
        if record.get('mask_valid') and record.get('overlap_mask'):
            old, origin = next(_masks([record]))
            new, offset = masks[slot]
            if lost(record.get('rf_pose', {}), old, new, origin, offset, masks[1-slot]):
                return True
    return False

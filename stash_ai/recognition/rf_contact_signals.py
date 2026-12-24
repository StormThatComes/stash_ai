"""Measure roll-invariant contact signals without editing a predicted mask."""
import numpy as np

from .mask_cleanup import inside
from .prompt_recovery import eligible


def leg_profile(mask, xy, valid):
    import cv2
    measured = valid & inside(mask, xy)
    if not (measured[11:13].any() and measured[13:15].any() and measured[15:17].all()):
        return None
    origin = xy[11:13][measured[11:13]].mean(axis=0)
    legs = xy[15:17] - origin
    axis = legs.mean(axis=0)
    length = np.linalg.norm(axis)
    if length < 32 or np.linalg.norm(legs, axis=1).max() > 2 * length:
        return None
    axis /= length
    if (legs @ axis).min() < .5 * length:
        return None
    normal = np.array([-axis[1], axis[0]])
    half = round(.88 * length)
    offsets = np.arange(-half, half + 1)
    centers = origin + np.arange(52, 131)[:, None] * axis * (length / 100)
    grid = centers[:, None, :] + offsets[None, :, None] * normal
    fg = inside(mask, grid.reshape(-1, 2)).reshape(len(centers), -1)
    width = max(1, round(.025 * length) | 1)
    smooth = cv2.morphologyEx(fg.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((1, width), np.uint8))
    # Count solid runs on each scanline, ignoring cracks, tiny islands and a single crossing.
    rows, edges = np.nonzero(np.diff(np.pad(smooth, ((0, 0), (1, 1))), axis=1))
    substantial = edges[1::2] - edges[::2] >= max(3, .055 * length)
    bands = np.bincount(rows[::2][substantial], minlength=len(centers))
    starts, stops = np.flatnonzero(np.diff(np.r_[False, bands >= 3, False])).reshape(-1, 2).T
    longest = int((stops - starts).max(initial=0))
    return dict(peak=int(bands.max()), consecutive=longest, flagged=longest >= 6)


def inspect(state, prediction, bounds):
    valid = eligible(*prediction, bounds, state.settings)[0]
    state.contact_points = prediction[0], valid, bounds
    for i, index in enumerate(state.indices):
        proposal = state.matches.get(index)
        if proposal is not None and index in state.active:
            measure(state, i, proposal.mask)


def measure(state, i, mask):
    """Also called for a previously unmatched box after instance reranking."""
    from .rf_pose_risk import unsupported
    from .rf_single_box import signals
    points, valid, bounds = state.contact_points
    xy = np.rint(points[i])
    trace = state.trace[state.indices[i]]
    for key in ('leg_profile', 'limb_width', 'extra_limb_regions', 'contact_signals', 'contact_unsupported', 'part_regions', 'confirmed_overhang_trial', 'rtmo_consensus_trial'):
        trace.pop(key, None)
    reasons = []
    if state.settings.get('rf_contact_profile'):
        profile = leg_profile(mask, xy, valid[i])
        if profile:
            trace['leg_profile'] = profile
            if profile['flagged']:
                reasons.append('extra_leg_bands')
    if state.settings.get('rf_contact_limb_width_check'):
        from .rf_limb_width import profile as limb_width
        widths = limb_width(mask, xy, valid[i])
        if widths:
            trace['limb_width'] = widths
            reasons.append('wide_limb')
    diagnostic = {}
    fraction = unsupported(mask, xy, valid[i], diagnostic=diagnostic)
    if fraction is not None:
        trace['contact_unsupported'] = round(fraction, 4)
    if fraction is not None and fraction >= .2:
        reasons.append('unsupported_area')
    elif fraction is not None and fraction >= .15 and state.settings.get('rf_contact_roi_retry'):
        reasons.append('local_overhang')
    _, heads = signals(state, bounds[i])
    if len(heads) >= 2:
        reasons.append('extra_head')
    from .rf_contact_priority import classify
    priority = classify(state,state.indices[i],mask,xy,valid[i],reasons,trace)
    if state.settings.get('rf_contact_parts') and (reasons or (fraction or 0.) >= .08):
        from .rf_contact_parts import labels, regions
        # Weak geometry alone may consume cached labels but cannot request a new forward pass.
        parts = (getattr(getattr(state,'contact_source',state),'part_labels',None)
                 if priority in ('observe','local') else labels(state))
        if parts is not None:
            counts = trace['part_regions'] = regions(mask, parts)
            if state.settings.get('rf_contact_parts_limb_check'):
                from .rf_parts_limbs import extras
                found = extras(mask, parts, points[i], valid[i])
                if found:
                    trace['extra_limb_regions'] = found
                    reasons.append('extra_limb_regions')
            if counts['heads'] >= 2:
                reasons.append('multiple_face_regions')
            if counts['feet'] >= 3:
                reasons.append('extra_foot_regions')
    independent = {'extra_head','extra_limb_regions','multiple_face_regions','extra_foot_regions'}
    if 'pair' in diagnostic and (independent.intersection(reasons) or priority == 'confirmed'):
        trace['confirmed_overhang_trial'] = dict(fraction=round(diagnostic['pair'],4),
                                                   flagged=diagnostic['pair'] >= .2)
    trace['contact_priority'] = ('normal' if set(reasons)-{'wide_limb','local_overhang'} else priority)
    if reasons:
        trace['contact_signals'] = reasons

"""Spend shared retries first on independent signs of merged people."""
from contextvars import ContextVar

current = ContextVar('vtt_contact_priority', default=True)


def sensitive(settings):
    return settings.get('rf_contact_mesh') and settings.get('rf_contact_mesh_trigger') == 'sensitive'


def enabled(settings):
    return settings.get('rf_mask_first') and any(settings.get(k) for k in (
        'rf_contact_profile','rf_contact_rtmo','rf_contact_roi_retry','rf_contact_parts',
        'rf_contact_mesh_candidates','rf_contact_limb_width_check','rf_contact_mesh_mode')
        if k!='rf_contact_mesh_mode' or settings.get(k) in ('adaptive','dual'))


def priority(trace):
    reasons = trace.get('contact_signals', ())
    independent = {'extra_head','multiple_face_regions','extra_foot_regions','extra_limb_regions'}
    if independent.intersection(reasons) and set(reasons) - independent:
        return 3
    if 'extra_leg_bands' in reasons or {'unsupported_area','wide_limb'} <= set(reasons):
        return 2
    if trace.get('contact_priority')=='observe':
        return -1
    return int(bool(reasons))


def local_rival(state, index, mask, xy, valid, widths):
    """Require a substantial second instance, clear of the measured skeleton."""
    import numpy as np
    from .mask_cleanup import inside
    if index in getattr(state,'local_rois',{}):
        return False
    own = xy[valid]
    if len(own)<3:
        return False
    tips = [w['tip'] for w in widths if 'tip' in w]
    size = int(mask.sum())
    for p in state.pool:
        if p.score<state.settings['min_mask_score'] or inside(p.mask,own).any():
            continue
        if tips and not inside(p.mask,tips).any():
            continue
        common = np.count_nonzero(mask & p.mask)
        if common>=max(state.settings['min_island_pixels'],.05*size,.65*np.count_nonzero(p.mask)):
            return True
    return False


def classify(state, index, mask, xy, valid, reasons, trace):
    if not reasons or set(reasons)-{'local_overhang','wide_limb'}:
        return 'normal'
    if not local_rival(state,index,mask,xy,valid,trace.get('limb_width',())):
        return 'observe'
    return 'local' if 'local_overhang' in reasons else 'confirmed'

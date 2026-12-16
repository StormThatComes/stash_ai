"""Use an explicit head comparison for the last, non-training pass only."""
import math
from .person_association import RIVAL_MARGIN


def auxiliary_limit(local, upper, peers):
    if (upper.get('head_mode') != 'nose_eyes' or set(upper.get('head_points', ())) != {0,1,2}
            or upper.get('checks',{}).get('mask') != 'confirmed'
            or upper.get('checks',{}).get('shoulders') != 'confirmed'
            or not upper.get('mask_available') or upper.get('head_error') is None):
        return .10
    limit = min(.15, local.get('thresholds',{}).get('head_error',.15))
    # A missing competing measurement must not be interpreted as a distant head.
    measured = False
    for p in peers:
        if p.get('reason') == 'separated_peer_box':
            continue
        error = p.get('head_error')
        if (p.get('competing_head') is not False or error is None or not math.isfinite(error)
                or error <= .25 or error - upper['head_error'] < RIVAL_MARGIN):
            return .10
        measured = True
    return limit if measured else .10

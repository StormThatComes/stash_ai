"""Bounded explanations of an exact comparison. Never rescore for diagnostics."""
import hashlib
from .body_numeric import domain


def rank(row, frozen, guard):
    scores = frozen.scores
    scores.trace = {}
    try:
        return frozen.rank(row, guard), scores.trace
    finally:
        scores.trace = None


def describe(scores, bank, trace):
    if not bank:
        return {}
    low = high = None
    h = hashlib.sha256()
    for ref in bank:
        key = scores._digest(ref['_vector']), domain(ref) if scores.mask_penalty else None
        value = trace.get(key)
        if value is None:
            return {}  # No guessed extremes for a certified or unmeasured bank.
        item = value, ref['id']
        if low is None or value < low[0]:
            low = item
        if high is None or value > high[0]:
            high = item
        h.update(ref['id'].encode() + b'\0')
    return dict(bank_key=h.hexdigest(), weakest_id=low[1], strongest_id=high[1],
                strongest_score=high[0], weakest_score=low[0], bank_size=len(bank))


def mask_stats(geometry):
    """Only numeric mask statistics, never coordinates, pixels or raw identifiers."""
    refinements = geometry.get('pose_refinement') if isinstance(geometry, dict) else None
    if not isinstance(refinements, dict):
        return {}
    result = {}
    for key in ('mask_pixels', 'mask_boundary_fraction', 'separated', 'mask_valid',
                'box_expanded', 'foreign_core_points', 'foreign_prompt_hits'):
        value = refinements.get(key)
        if type(value) in (float, int, bool):
            result[key] = value
    for name in ('detector_bounds', 'bounds'):
        box = refinements.get(name)
        if isinstance(box, (list, tuple)) and len(box)==4 and all(type(n) in (int,float) for n in box):
            result[name+'_area'] = max(0,box[2]-box[0])*max(0,box[3]-box[1])
    return result

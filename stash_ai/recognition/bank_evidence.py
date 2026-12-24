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
    from .contact_profile import changed
    result = changed(refinements)
    for key in ('mask_pixels', 'mask_boundary_fraction', 'separated', 'mask_valid',
                'box_expanded', 'foreign_core_points', 'foreign_prompt_hits', 'rf_peer_preserved'):
        value = refinements.get(key)
        if type(value) in (float, int, bool):
            result[key] = value
    for name in ('detector_bounds', 'bounds'):
        box = refinements.get(name)
        if isinstance(box, (list, tuple)) and len(box)==4 and all(type(n) in (int,float) for n in box):
            result[name+'_area'] = max(0,box[2]-box[0])*max(0,box[3]-box[1])
    return result


def influence(scores, bank, trace, settings, *, minimum=False):
    """Remove the strongest physical vote, preserving the original aggregation."""
    from .body_identity import independent
    from .body_numeric import pixel
    if not bank or len(bank) > 512:
        return dict(status='budget' if bank else 'missing')
    votes = {}
    for ref in bank:
        key = scores._digest(ref['_vector']), domain(ref) if scores.mask_penalty else None
        if key not in trace:
            return dict(status='unmeasured')
        crop = pixel(ref) or ('observation', ref['id'])
        votes.setdefault(crop, (trace[key], ref['id']))
    best = max(votes, key=lambda k: votes[k][0])
    score, witness = votes.pop(best)
    result = dict(status='measured' if votes else 'singleton', strongest=witness, strongest_score=score,
                  distinct_votes=len(votes)+1, aggregation='minimum' if minimum else 'mean')
    if votes:
        rest = [ref for ref in bank if (pixel(ref) or ('observation', ref['id'])) != best]
        values = [v for v, _ in votes.values()]
        result.update(without_strongest=min(values) if minimum else sum(values)/len(values),
                      remaining_support=len(independent(rest, settings)))
    return result


def compare_influence(proof, frozen, bank, trace):
    """Explain a close claim on both measured sides. No reranking or new scores."""
    own = influence(frozen.scores, bank, trace, frozen.settings, minimum=id(bank) not in frozen.support and not hasattr(bank, "support"))
    rival = influence(frozen.scores, frozen.best_modes[proof['rival']], trace, frozen.settings)
    if 'without_strongest' in own:
        own['margin_without_strongest'] = own['without_strongest'] - proof['runner']
        own['support_passes'] = own['remaining_support'] >= proof['required_support']
        own['margin_passes'] = own['margin_without_strongest'] >= proof['required_margin']
        own['score_passes'] = own['without_strongest'] >= proof['threshold']
    proof['bank_evidence']['influence'] = dict(winner=own, rival=rival)


def export_influence(data):
    from .fragmentation_records import obs, code, numbers
    output = {}
    for side in ('winner', 'rival'):
        entry = data.get(side) or {}
        output[side] = dict(status=code(entry.get('status')), strongest=obs(entry.get('strongest')),
            aggregation=code(entry.get('aggregation')),
            **numbers(entry, ('strongest_score', 'distinct_votes', 'without_strongest', 'remaining_support',
                              'margin_without_strongest', 'support_passes', 'margin_passes', 'score_passes')))
    return output

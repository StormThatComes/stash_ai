"""A repeated VTT origin does not order two independent recordings."""


def separate(a, b):
    origin = a.get('clock_origin')
    return (a['scan'] != b['scan'] and type(origin) in (int, float)
            and origin >= 0 and origin == b.get('clock_origin'))


def step(a, b, limit):
    if separate(a, b):
        # Bound local durations without inventing a gap between recordings.
        t = a['clock_origin']
        return 0 <= a['seconds'] - t <= min(10, 2 * limit) and 0 <= b['seconds'] - t <= min(10, limit)
    return 0 < b['seconds'] - a['seconds'] <= limit


def ordered(a, b):
    """Use scan origins only to veto invalid or reset cross-scan ordering."""
    import math
    if a['scan'] == b['scan']:
        return True
    x, y = a.get('clock_origin'), b.get('clock_origin')
    return (all(type(v) in (float, int) and math.isfinite(v) for v in (x, y))
            and 0 <= x <= a['seconds'] < y <= b['seconds'])

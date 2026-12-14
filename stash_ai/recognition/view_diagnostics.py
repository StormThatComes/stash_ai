"""Bounded sensitivity measurements for frozen face evidence."""
from .database import encoded
from .clustering import core_floor


def distribution(left, right, threshold, cohesion):
    import numpy as np
    # Leave-one-out and percentiles are descriptive only. No trimmed scores
    # are used to authorize a merge, even when there is only one outlier.
    if len(left.examples)*len(right.examples) > 65536:
        return dict(complete=False, reason='diagnostic_limit')
    values = np.asarray(left.examples) @ np.asarray(right.examples).T
    low = np.unravel_index(values.argmin(), values.shape)
    below = values < cohesion
    remaining = []
    for axis, i in enumerate(low):
        if values.shape[axis] > 1:
            reduced = np.delete(values, i, axis)
            remaining.append(dict(minimum=float(reduced.min()), mean=float(reduced.mean())))
        else:
            remaining.append(None)
    def adjusted(v):
        floor = core_floor(v.examples, threshold)
        n = v.support_count
        return threshold + (floor-threshold)*min(1., max(0., (n-1)/3))
    trial = min(map(adjusted, (left,right)))
    return dict(complete=True, comparisons=values.size, p05=float(np.quantile(values,.05)),
                violations=int(below.sum()), affected_witnesses=[int(below.any(axis=i).sum()) for i in (1,0)],
                leave_weakest_out=remaining, experimental_internal_floor=trial,
                experimental_mean_pass=bool(values.mean() >= trial))


def local_scores(db, scan, left, right):
    import numpy as np
    def select(v):
        ids = {r[0] for r in db.execute('SELECT id FROM observations WHERE scan=? AND '
            'id IN (SELECT value FROM json_each(?))', (scan, encoded(v.support)))}
        return [s for i,s in zip(v.support, v.examples) if i in ids]
    a, b = select(left), select(right)
    if not a or not b:
        return dict(available=False, support=[len(a),len(b)])
    from .run_cache import cross_scores
    low, mean = cross_scores(a,b)
    present = db.execute('SELECT 1 FROM members m JOIN observations o ON m.observation=o.id '
        'JOIN observations x ON x.scan=o.scan AND x.cue=o.cue JOIN members n ON n.observation=x.id '
        'WHERE o.scan=? AND m.person=? AND n.person=? AND x.id<>o.id LIMIT 1',
        (scan, left.group.identifier, right.group.identifier)).fetchone()
    return dict(available=True, support=[len(a), len(b)], cross_minimum=low, cross_mean=mean,
                co_present_observed=bool(present))


def physical_overlap(db, people):
    """Distinguish a detector link from other same-cue body claims. Corrections invalidate links."""
    from .body_identity import available
    if not available(db):
        return 'unavailable'
    query = """
    SELECT b.face=o.id AND COALESCE(json_extract(bm.proof,'$.contact_correction.original_face')=o.id,0)=0
    FROM members fm JOIN observations o ON o.id=fm.observation
    JOIN body_observations b ON b.scan=o.scan AND b.cue=o.cue
    JOIN body_members bm ON bm.observation=b.id AND bm.status='accepted'
    WHERE fm.person=? AND bm.person=? AND o.rejected IS NULL
      AND json_extract(bm.proof,'$.reason') IS NOT 'contact_face_attachment'
    """
    linked = False
    for owners in (people, people[::-1]):
        for (same,) in db.execute(query, owners):
            if not same:
                return 'distinct_or_unresolved'
            linked = True
    both = db.execute("SELECT 1 FROM body_members m JOIN body_observations a ON a.id=m.observation "
        "JOIN body_observations b ON a.scan=b.scan AND a.cue=b.cue AND a.id<>b.id "
        "JOIN body_members n ON n.observation=b.id WHERE m.person=? AND n.person=? "
        "AND json_extract(m.proof,'$.reason') IS NOT 'contact_face_attachment' "
        "AND json_extract(n.proof,'$.reason') IS NOT 'contact_face_attachment' "
        "AND m.status='accepted' AND n.status='accepted' LIMIT 1", people).fetchone()
    return 'distinct_or_unresolved' if both else 'same_detector_link' if linked else 'no_body_overlap'

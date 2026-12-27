"""Recheck both silhouettes when a cut has separated the two positions."""
import uuid

from .body_identity import independent
from .foreground_clock import ordered
from .foreground_motion import frame_distance
from .foreground_positions import collect, contested, _bounds
from .foreground_scenes import writable
from .rf_instances import iou


def verify(db, scene, start, end, room):
    left, right = scene.by_cue[start], scene.by_cue[end]
    if not all(2 <= len(rows) <= 16 for rows in (left, right)):
        return
    rows = left + right
    if (not all(r.get('selected') for r in rows) or left[0]['scan'] == right[0]['scan']
            or not any(r['proof'].get('reason') == 'ambiguous_background_motion' for r in rows)
            or not any(r['proof'].get('reason') == 'body_scene_core' and r['status'] == 'provisional'
                       for r in rows)):
        return
    # Require exactly two complete, disjoint results. Reject a third possibility.
    pixels = collect(db, rows, room)
    if len(pixels) != 2 or len({f for *_, u, v in pixels for f in (u, v)}) != 4:
        return
    lookup = {r['id']: r for r in rows}
    pairs = [(lookup[a], lookup[b]) for a, b, *_ in pixels]
    if any(iou(_bounds(a), _bounds(b)) for a,b in zip(*pairs)):
        return
    root = other = None
    values = []
    for (a, b), (_, _, overlap, *_) in zip(pairs, pixels):
        if (not ordered(a, b) or not 0 < b['seconds'] - a['seconds'] <= 3
                or frame_distance(a, b) > 10 or len(independent([a, b], scene.settings)) != 2
                or not all(scene.eligible(r) for r in (a,b))):
            return
        score = scene.score(a,b)
        lead = score - max(scene.rival(a,b),scene.rival(b,a))
        if (not score >= max(.7, scene.floor + .2) or not lead >= max(.2, 2 * scene.margin)
                or contested(scene, a, b, score)):
            return
        main, support = (a,b) if a.get('face') else (b,a)
        if (support.get('person') or support['status'] != 'withheld'
                or support['proof'].get('reason') != 'body_anchor_keypoint_rules'):
            return
        reason = main['proof'].get('reason')
        if reason == 'ambiguous_background_motion' and not main['person'] and main['status'] == 'withheld':
            other = main, support
        elif (reason == 'body_scene_core' and main['status'] == 'provisional'
              and main['proof'].get('independent_support') == 1 and main['person']
              and len(scene.groups[main['person']]) == 1 and writable(db, main['person'], main['scan'])):
            root = main, support
        else:
            return
        values.append(dict(score=score, margin=lead, mask_iou=overlap, witness_ids=[a['id'],b['id']]))
    if not root or not other or root[0]['scan'] == other[0]['scan']:
        return
    newcomer = str(uuid.uuid5(uuid.NAMESPACE_URL, 'masked-occupant-cut:' + other[0]['id']))
    if newcomer in scene.groups or (db.execute('SELECT 1 FROM people WHERE id=?', (newcomer,)).fetchone()
                                     and not writable(db, newcomer, other[0]['scan'])):
        return
    proof = dict(companion_id=newcomer, witness_ids=[r['id'] for pair in pairs for r in pair],
                 pairs=values, minimum=min(x['score'] for x in values), margin=min(x['margin'] for x in values))
    return 'mask_occupant_return', [(root[0]['person'], root), (newcomer, other)], proof

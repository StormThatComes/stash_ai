"""Revalidate two adjacent subjects at their original bitmap and cue addresses."""
import json
import math

from . import foreground_pair_pixels as heads
from . import foreground_torso_pixels as torsos
from .body_identity import independent, quality
from .contact_face_evidence import retained
from .cue_continuity import continuous
from .foreground_clock import separate
from .foreground_motion import signature
from .foreground_scenes import writable


def _regions(db, pair, *, limit=16):
    result = {}
    for r in pair:
        boxes = []
        cue = r['cue'] - r.get('scene_offset', 0)
        for raw, in db.execute('SELECT geometry FROM observations WHERE scan=? AND cue=? LIMIT ?',
                               (r['scan'], cue, limit + 1)):
            g = json.loads(raw)
            if (not isinstance(g, list) or len(g) < 4 or len(boxes) >= limit
                    or any(type(v) not in (int,float) or not math.isfinite(v) for v in g[:4])):
                return
            x,y,w,h = g[:4]
            boxes.append([x,y,x+w,y+h])
        result[r['cue']] = boxes
    return result


def _linked(scene, pair):
    a,b = pair
    if (bool(a.get('face_rejected')) == bool(b.get('face_rejected'))
            or len(independent(pair,scene.settings)) != 2):
        return
    linked = [r for r in pair if r.get('_face_vector') is not None]
    if len(linked) != 1:
        return
    link = retained(linked[0], quality(linked[0]))
    if (not link.get('confirmed') or link.get('reason') != 'same_frame_head_torso'
            or any(r['proof'].get('reason') != 'contact_birth_pending' or r['status'] != 'provisional'
                   or not r['person'] or len(scene.groups[r['person']]) != 1 for r in pair)):
        return
    score = scene.score(a,b)
    gap = score - max(scene.rival(a,b), scene.rival(b,a))
    if score >= scene.floor + max(.2,2*scene.margin) and gap >= max(.15,2*scene.margin):
        return a['person'], dict(score=score,margin=gap)


def matches(db, scene, left, right, room):
    cfg = scene.settings
    if (not left or not right or not room or not cfg.get('scene_match_bonus')
            or max(cfg['min_support'], cfg['contact_birth_support']) > 2):
        return
    if left[0]['cue'] > right[0]['cue']:
        left,right = right,left
    start, end = max(r['cue'] for r in left), min(r['cue'] for r in right)
    if start+1 != end or end != right[0].get('scene_offset') or separate(left[0],right[0]):
        return
    from .foreground_small_profile import boundary
    yield from boundary(db, scene, start, end, room)
    from .foreground_partial_cut import match
    if partial := match(db, scene, start, end, room):
        yield partial
    from .foreground_occupant_cut import verify
    if alternative := verify(db, scene, start, end, room):
        yield alternative
    for torso, check in ((False, heads._candidate),(True, torsos.candidate)):
        groups = [[r for r in scene.by_cue[i] if check(r)] for i in (start,end)]
        if any(len(g) != 1 for g in groups):
            continue
        a,b = pair = [g[0] for g in groups]
        if (not 0 < b['seconds'] - a['seconds'] <= 3 or quality(a)['frame_size'] != quality(b)['frame_size']
                or any(not r['selected'] or not scene.unclaimed(r) or
                       (r['person'] and not writable(db, r['person'], r['scan'])) for r in pair)):
            continue
        if torso and (not signature(a) or not signature(b)
                      or not continuous(quality(a)['frame_signature'], quality(b)['frame_signature'])):
            continue
        result = torsos.support(scene, pair) if torso else _linked(scene, pair)
        if not result:
            continue
        owner, metrics = result
        regions = _regions(db, pair)
        if regions is None:
            continue
        measure = torsos.measure if torso else heads._measure
        if proof := measure(db, pair, regions, room):
            yield 'mask_pixel_return', [(owner,pair)], dict(proof, torso_only=torso, **metrics)

"""Reconcile two complete, provisional bodies when face quality fails."""
from itertools import combinations
import json
import math

from .body_identity import independent, quality
from .foreground_clock import ordered as clock_order
from .foreground_identity import evidence
from .foreground_motion import frame_distance
from .foreground_occupancy import _intersection, _measured_crop, _read_mask
from .foreground_scenes import writable


def candidate(r):
    if (r['status'] != 'provisional' or not r.get('person') or r.get('face_person')
            or r.get('_face_vector') is not None or (r.get('face') and not r.get('face_rejected'))
            or r['proof'].get('reason') not in ('contact_birth_pending', 'body_scene_core')
            or r['proof'].get('global_merge')):
        return False
    m = evidence(r)
    if not m or not m['frame'] or m['head'] < 2 or m['torso'] != 4:
        return False
    q = quality(r)
    review = q['contact_review']
    return (q.get('source_gap') is False and q.get('pixel_digest')
            and not review.get('signals') and not review.get('peer_head_hits')
            and not review.get('peer_only_joints') and not review.get('unresolved_peer_overlap')
            and not (review.get('peers') or {}).get('max_peer_core_hits')
            and (q.get('mask_overlap_peak') or 0.) < .01)


def _head(db, row, pose, ref, mask):
    """A rejected face is only an exclusion region. It cannot supply a vote."""
    cue = row['cue'] - row.get('scene_offset', 0)
    x, y = ref['bounds'][:2]
    points = pose.get('keypoints') or []
    support = set(ref.get('support_indices', ())) & set(range(5))
    if (not support or len(points) <= max(support) or
            any(not isinstance(points[i], list) or len(points[i]) < 2 or
                any(type(v) not in (int, float) or not math.isfinite(v) for v in points[i][:2])
                for i in support)):
        return
    occupied = None
    for i, (oid, raw, rejected) in enumerate(db.execute(
            'SELECT id,geometry,rejected FROM observations WHERE scan=? AND cue=? LIMIT 33',
            (row['scan'], cue))):
        g = json.loads(raw)
        if (i >= 32 or not isinstance(g, list) or len(g) < 4
                or any(type(v) not in (int, float) or not math.isfinite(v) for v in g[:4])):
            return
        l, t, w, h = g[:4]
        l, t, u, v = map(round, (l, t, l+w, t+h))
        if l >= u or t >= v:
            return
        area = mask[max(0,t-y):max(0,v-y), max(0,l-x):max(0,u-x)]
        ratio = float(area.sum()) / ((u-l)*(v-t))
        if ratio < .15:
            continue
        if (occupied or not rejected or ratio < .8 or row.get('face') not in (None, oid)
                or not any(l <= points[j][0] < u and t <= points[j][1] < v for j in support)):
            return
        occupied = oid
    if row.get('face') and row['face'] != occupied:
        return
    return bool(occupied)


def verify(db, scene, pair, room):
    a, b = pair
    cfg = scene.settings
    if (not cfg.get('scene_match_bonus') or max(cfg['contact_birth_support'], cfg['min_support']) > 2
            or scene.window < 2 or b['cue'] != a['cue'] + 1 or not clock_order(a, b)
            or not 0 < b['seconds'] - a['seconds'] <= 3 or frame_distance(a, b) > 10
            or len(independent(pair, cfg)) != 2 or not all(candidate(r) and scene.eligible(r) for r in pair)
            or max(scene.mask(r)['head'] for r in pair) < 4):
        return
    direct = scene.score(a, b)
    gap = direct - max(scene.rival(a, b), scene.rival(b, a))
    if direct < max(.7, scene.floor + .2) or gap < max(.2, 2 * scene.margin):
        return
    masks, regions, areas, confidence = [], [], [], []
    for r in pair:
        pose = json.loads(r['geometry'])
        ref = pose['pose_refinement']
        if not _measured_crop(pose, ref):
            return
        x, y, u, v = ref['bounds']
        room -= 2048 + 3 * (u-x) * (v-y)
        if room < 0:
            return
        mask = _read_mask(db, (r, ref, None))
        if not mask:
            return
        hit = _head(db, r, pose, ref, mask[1])
        if hit is None:
            return
        masks.append(mask)
        regions.append(hit)
        areas.append(ref['mask_pixels'])
        confidence.append(ref.get('mask_score') or 0.)
    shared = _intersection(*masks)
    iou = shared / (sum(areas) - shared)
    # A weaker overlap needs two geometrically verified head regions and
    # large, high-confidence subjects. Mere box agreement is never enough.
    w, h = scene.mask(a)['frame']
    if (not any(regions) or min(confidence) < .6 or max(areas) > 1.6 * min(areas)
            or iou < .7 and (iou < .4 or not all(regions) or min(confidence) < .85
                             or min(areas) < .05 * w * h)):
        return
    return dict(witness_ids=[a['id'], b['id']], score=direct, margin=gap,
                mask_iou=iou, rejected_head_regions=sum(regions))


def plans(db, fragments, settings, scores, guard, room):
    from .foreground_side_pixels import plans as profiles
    yield from profiles(db,fragments,settings,scores,guard,room)
    from .foreground_fragments import context_for, proposal
    parts = [f for f in fragments if f[0]['selected'] and any(candidate(r) for r in f[1])]
    for size in (1, 2):
        for selected in combinations(parts, size):
            ordered = sorted(selected, key=lambda p: min(r['seconds'] for r in p[1]))
            ctx = context_for(ordered, settings, scores, guard)
            if not ctx:
                continue
            scene = ctx[0]
            for cue, rows in scene.by_cue.items():
                for a in rows:
                    if not candidate(a):
                        continue
                    for b in scene.by_cue.get(cue+1, ()):
                        if not candidate(b) or (a['scan'] != b['scan']) != (size == 2):
                            continue
                        group = [a, b]
                        owners = {r['person'] for r in group}
                        if (len(owners) != size or sum(len(scene.groups[p]) for p in owners) != 2
                                or not all(writable(db, r['person'], r['scan']) for r in group)):
                            continue
                        if proof := verify(db, scene, group, room):
                            plan = proposal(db, scene, 'mask_body_pair', [(a['person'], group)], proof)
                            if plan:
                                yield plan

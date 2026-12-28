"""Corroborate a partly visible torso without assigning a neighbouring head."""
from collections import Counter, defaultdict
import json

from .body_identity import independent, quality
from .foreground_identity import accept, evidence
from .foreground_occupancy import _intersection, _measured_crop, _read_mask


def candidate(r):
    q = quality(r)
    mask = evidence(r)
    if (not mask or mask['head'] or mask['torso'] != 4 or not mask['frame']
            or r.get('face') or r.get('face_person') or r.get('_face_vector') is not None
            or q.get('source_gap') or q.get('mask_overlap_peak') != 0
            or (q.get('unverified_box_peak') or 0.) >= .25):
        return False
    review = q['contact_review']
    ref = json.loads(r['geometry'])['pose_refinement']
    w,h = mask['frame']
    return (mask['pixels'] >= .08*w*h and (ref.get('mask_score') or 0.) >= .9
            and not review.get('unresolved_peer_overlap') and not review.get('peer_head_hits')
            and not (review.get('peers') or {}).get('max_peer_core_hits')
            and not set(review.get('signals', ())) - {'incomplete_close_view'})


def measure(db, pair, regions, room):
    masks, counts = [], []
    peak = 0.
    for r in pair:
        pose = json.loads(r['geometry'])
        ref = pose['pose_refinement']
        if not _measured_crop(pose,ref):
            return
        x,y,u,v = ref['bounds']
        room -= 2048 + 3*(u-x)*(v-y)
        if room < 0:
            return
        mask = _read_mask(db, (r,ref,None))
        if mask is None:
            return
        boxes = regions.get(r['cue'], ())
        if len(boxes) > 16:
            return
        for box in boxes:
            l,t,right,bottom = map(round, box)
            if right <= l or bottom <= t:
                return
            bits = mask[1][max(0,t-y):max(0,bottom-y),max(0,l-x):max(0,right-x)]
            peak = max(peak, float(bits.sum()) / ((right-l)*(bottom-t)))
            if peak >= .15:
                return
        masks.append(mask)
        counts.append(ref['mask_pixels'])
    shared = _intersection(*masks)
    iou = shared / (sum(counts) - shared)
    if iou >= .5 and max(counts) <= 1.6*min(counts):
        return dict(iou=iou, other_face_peak=peak, witness_ids=[r['id'] for r in pair])


def collect(db, rows, regions, room):
    cues = defaultdict(list)
    for r in rows:
        if candidate(r):
            cues[r['cue']].append(r)
    result = {}
    for cue, group in cues.items():
        following = cues.get(cue+1, ())
        if len(group) != 1 or len(following) != 1:
            continue
        a,b = group[0],following[0]
        qa,qb = quality(a),quality(b)
        if (not qb.get('transition_verified') or qa.get('view_shot') is None
                or qa['view_shot'] != qb.get('view_shot') or qa['frame_size'] != qb['frame_size']
                or not 0 < b['seconds'] - a['seconds'] <= 3):
            continue
        if proof := measure(db, (a,b), regions, room):
            result[a['id']] = proof
    return result


def support(scene, pair):
    cfg = scene.settings
    if max(cfg['min_support'], cfg['contact_birth_support']) > 2 or not cfg.get('scene_match_bonus'):
        return
    decisions = scene.decisions
    roots = [r for r in pair if decisions[r['id']].get('reason') == 'contact_birth_pending'
             and decisions[r['id']]['status'] == 'provisional']
    if len(roots) != 1 or len(independent(pair, cfg)) != 2:
        return
    root, = roots
    owner = decisions[root['id']]['person']
    other = decisions[next(r['id'] for r in pair if r is not root)]
    if (not owner or owner in scene.protected or len(scene.groups[owner]) != 1
            or other.get('person') or other['status'] != 'withheld' or other.get('reason') != 'body_anchor_keypoint_rules'
            or any(not 2 <= len(scene.by_cue[r['cue']]) <= 16 or not scene.unclaimed(r)
                   or (r['cue'],owner) in scene.reserved or not candidate(r) for r in pair)):
        return
    a,b = pair
    score = scene.score(a,b)
    gap = score - max(scene.rival(a,b),scene.rival(b,a))
    if score >= scene.floor + max(.2,2*scene.margin) and gap >= max(.15,2*scene.margin):
        return owner, dict(score=score, margin=gap)


def confirm(scene, pixels):
    if not pixels or scene.window < 2:
        return
    rows = {r['id']:r for group in scene.by_cue.values() for r in group}
    plans = []
    for proof in pixels.values():
        pair = [rows.get(oid) for oid in proof['witness_ids']]
        if all(pair) and (result := support(scene, pair)):
            owner, metrics = result
            plans.append((owner, pair, dict(proof, **metrics)))
    used = Counter(r['id'] for _, pair, _ in plans for r in pair)
    for owner, pair, proof in plans:
        if all(used[r['id']] == 1 for r in pair):
            for r in pair:
                accept(scene.decisions[r['id']], owner, 'mask_torso_pixels', mask_pixels_pair=proof)


def _partial(row):
    """A missing head cannot seed a reference. Check for an isolated torso instead."""
    mask = evidence(row)
    if (not mask or mask['head'] or mask['torso'] < 3 or not mask['frame']
            or row.get('face') or row.get('face_person') or row.get('_face_vector') is not None):
        return
    q = quality(row)
    review = q['contact_review']
    if (q.get('source_gap') is not False or q.get('mask_overlap_peak') != 0
            or not q.get('pixel_digest') or (q.get('unverified_box_peak') or 0.) > .1
            or review.get('signals') or review.get('peer_only_joints') or review.get('peer_head_hits')
            or review.get('unresolved_peer_overlap') or (review.get('peers') or {}).get('max_peer_core_hits')):
        return
    pose = json.loads(row['geometry'])
    ref = pose['pose_refinement']
    w,h = mask['frame']
    if (_measured_crop(pose, ref) and mask['pixels'] >= .05*w*h and (ref.get('mask_score') or 0.) >= .75
            and {11,12}.issubset(ref['support_indices'])):
        return pose, ref


def _visible_side(pose, ref, pixels, regions):
    """Test actual mask membership. Overlapping rectangles alone are inconclusive."""
    import numpy as np
    from .face_pose_points import pose_points, point_conflicts

    (x,y,_,_), bits = pixels
    for box in regions:
        l,t,r,b = map(round, box)
        if (r <= l or b <= t or bits[max(t-y,0):max(b-y,0), max(l-x,0):max(r-x,0)].any()):
            return
    if {11,12} & point_conflicts(pose).keys():
        return
    points = pose_points(pose)
    for shoulder in (5,6):
        hip, knee = shoulder+6, shoulder+8
        if shoulder not in ref['support_indices'] or not {shoulder,hip,knee} <= points.keys():
            continue
        coords = np.array([points[k] for k in (shoulder,hip,knee)]) - [x,y]
        lengths = np.linalg.norm(np.diff(coords, axis=0), axis=1)
        if min(lengths) < 6:
            continue
        if all(bits[tuple(np.linspace(a,b,25).astype(int).T[::-1])].all()
               for a,b in zip(coords,coords[1:])):
            return shoulder


def partial_torsos(db, rows, regions, room):
    """Retain a small measurement for each cue. Release its bitmap before decoding another."""
    result = {}
    for r in rows:
        boxes = regions.get(r['cue'], ())
        if len(boxes) > 16 or not (item := _partial(r)):
            continue
        pose, ref = item
        x,y,u,v = ref['bounds']
        if room < 2048 + 3*(u-x)*(v-y):
            continue
        pixels = _read_mask(db, (r, ref, None))
        if pixels and (side := _visible_side(pose, ref, pixels, boxes)):
            result[r['id']] = side
        del pixels
    return result


def confirm_partial(scene, record):
    """No clock or position matching. Demand reciprocal appearance across two distinct cues."""
    import itertools
    import uuid
    from .body_origins import physical_key

    sides = record.get('partial_torsos')
    cfg = scene.settings
    if (not sides or len(sides)<2 or not cfg.get('scene_match_bonus')
            or max(cfg['min_support'], cfg['contact_birth_support']) > 2
            or not 2 <= len(scene.by_cue) <= scene.window
            or any(len(group)>16 for group in scene.by_cue.values())):
        return
    candidates = []
    for group in scene.by_cue.values():
        for r in group:
            d = scene.decisions[r['id']]
            if (r['id'] in sides and len(group)>=2 and scene.eligible(r) and not d.get('person')
                    and d['status']=='withheld' and d['reason']=='body_anchor_keypoint_rules'
                    and d.get('attachment_blocker')=='no_eligible_core'):
                candidates.append(r)
    if len(candidates) > 16:
        return
    required = max(.1, 2 * scene.margin)
    plans = []
    for a,b in itertools.combinations(sorted(candidates,key=lambda r:r['cue']),2):
        if (a['scan']!=b['scan'] or a['cue']==b['cue'] or a['seconds']==b['seconds']
                or len(independent([a,b],cfg))!=2):
            continue
        first, second = scene.mask(a), scene.mask(b)
        low, high = sorted([first['pixels'], second['pixels']])
        if (first['frame']!=second['frame'] or high > 1.6*low
                or not (first['separated'] or second['separated'])):
            continue
        score = scene.score(a,b)
        if not score >= max(.5, scene.floor + required):
            continue
        gap = score - max(scene.rival(a,b),scene.rival(b,a))
        if not gap >= required:
            continue
        # A third similar sighting can indicate a tie or an existing owner.
        if any(scene.score(r, peer) >= (scene.floor if scene.decisions[peer['id']]['status']=='accepted'
                                       else score-scene.margin)
               for cue, group in scene.by_cue.items() if cue not in (a['cue'],b['cue'])
               for peer in group for r in (a,b)):
            continue
        plans.append((a,b,score,gap))
    used = Counter(r['id'] for a,b,*_ in plans for r in (a,b))
    for a,b,score,gap in plans:
        if used[a['id']]!=1 or used[b['id']]!=1:
            continue
        owner = str(uuid.uuid5(uuid.NAMESPACE_URL, 'masked-track:' + physical_key(record,a)))
        if (owner in scene.groups or owner in scene.protected
                or any((r['cue'],owner) in scene.reserved for r in (a,b))):
            continue
        proof = dict(score=score, margin=gap, partial_torsos=True, witness_ids=[a['id'],b['id']],
                     visible_shoulders=[sides[a['id']],sides[b['id']]])
        for r in (a,b):
            accept(scene.decisions[r['id']],owner,'mask_pair_evidence',mask_pair=proof)

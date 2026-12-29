"""Recheck a separated torso at a scan boundary against its actual crop."""

import json
import math

from .body_identity import independent, quality
from .face_pose_points import pose_points
from .foreground_clock import ordered
from .foreground_occupancy import _measured_crop, _read_mask
from .foreground_scenes import writable


def check_pixels(db, row, room, *, shoulder=False):
    pose = json.loads(row['geometry'])
    ref = pose['pose_refinement']
    if not _measured_crop(pose, ref):
        return
    x,y,u,v = ref['bounds']
    if room < 2048 + 3*(u-x)*(v-y):
        return
    result = _read_mask(db, (row, ref, None))
    if result is None:
        return
    bits = result[1]
    points = pose.get('keypoints') or []
    indices = set(ref['support_indices']) & {5,6,11,12}
    if shoulder:
        indices.update({1,2})
    elif not {11,12} <= indices:
        return
    # A retained support index alone can refer to an occluded, borrowed
    # or disputed prediction. Verify the original measurements first.
    indices.update(set(ref['support_indices']) & set(range(5)))
    if not indices <= pose_points(pose).keys():
        return
    for i in indices:
        if (len(points) <= i or not isinstance(points[i], list) or len(points[i]) < 2
                or not all(type(a) in (float,int) and math.isfinite(a) for a in points[i][:2])):
            return
        a,b = map(round, points[i][:2])
        if not (x <= a < u and y <= b < v and bits[b-y,a-x]):
            return
    # Match the original (scan, cue, face) address. Never accept or promote
    # an unassigned face just because it falls inside a body bitmap.
    cue = row['cue'] - row.get('scene_offset', 0)
    linked = row.get('face')
    found = False
    peak = 0.
    for n,(oid,raw) in enumerate(db.execute(
            "SELECT id,geometry FROM observations WHERE scan=? AND cue=? LIMIT 17", (row['scan'],cue))):
        box = json.loads(raw)
        if (n >= 16 or not isinstance(box,list) or len(box) < 4
                or any(type(a) not in (int,float) or not math.isfinite(a) for a in box[:4])):
            return
        l,t,w,h = map(round,box[:4])
        if min(w,h) <= 0:
            return
        area = bits[max(0,t-y):max(0,t+h-y), max(0,l-x):max(0,l+w-x)]
        overlap = float(area.sum()) / (w*h)
        if linked and oid == linked:
            if overlap < (.8 if shoulder else .5):
                return
            found = True
        else:
            peak = max(peak, overlap)
    if peak < .15 and (not linked or found):
        return peak


def match(db, scene, start, end, room):
    # No extrapolation of image coordinates between VTT observations.
    if any(len(scene.by_cue[i]) != 1 for i in (start, end)):
        return
    a,b = pair = [scene.by_cue[i][0] for i in (start,end)]
    if (not ordered(a,b) or not 0 < b['seconds'] - a['seconds'] <= 3
            or len(independent(pair,scene.settings)) != 2):
        return
    for r in pair:
        m = scene.mask(r)
        q = quality(r)
        review = q.get('contact_review') or {}
        if (not r['selected'] or not scene.eligible(r) or m['torso'] < 3 or not m['frame']
                or q.get('source_gap') is not False or q.get('mask_overlap_peak')
                or review.get('signals') or review.get('unresolved_peer_overlap')
                or review.get('peer_head_hits') or (review.get('peers') or {}).get('max_peer_core_hits')
                or (r.get('face') and not r.get('face_rejected'))):
            return
    root,query = sorted(pair, key=lambda r: -scene.mask(r)['head'])
    owner = root['person']
    p = query['proof']
    d = root['proof']
    if (not scene.mask(root)['head'] or scene.mask(query)['head'] or not scene.mask(query)['separated']
            or query.get('face') or query['person'] or query['status'] != 'withheld'
            or p.get('reason') != 'body_anchor_keypoint_rules'
            or (p.get('separated_torso') or {}).get('peer')
            or not owner or root['status'] != 'provisional' or len(scene.groups[owner]) != 1
            or d.get('role') != 'anchor' or d.get('reason') != 'body_scene_core'
            or d.get('independent_support') != 1 or not writable(db, owner, root['scan'])
            or scene.mask(a)['frame'] != scene.mask(b)['frame']):
        return
    sizes = [scene.mask(r)['pixels'] for r in pair]
    if max(sizes) > 1.6*min(sizes):
        return
    score = scene.score(a,b)
    if not score >= max(.5, scene.floor + max(.2, 2*scene.margin)):
        return
    rival = max((scene.score(r,t) for r in pair for group in scene.by_cue.values()
                 for t in group if t is not a and t is not b), default=-1.)
    if score-rival < max(.15, 2*scene.margin):
        return
    peaks = [check_pixels(db,r,room) for r in pair]
    if None not in peaks:
        return 'mask_pixel_return', [(owner,pair)], dict(
            score=score, margin=score-rival, other_face_peak=max(peaks), separated_torso=True,
            witness_ids=[a['id'],b['id']])

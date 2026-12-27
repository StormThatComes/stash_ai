"""Measure compact mask evidence before dispatching SQLite-free scene tasks."""
from collections import defaultdict
import json
import math

from .body_identity import independent, quality
from .contact_face_evidence import retained
from .foreground_identity import accept, evidence
from .foreground_occupancy import _intersection, _measured_crop, _read_mask


def _head(row, boxes, pose, ref, bits):
    raw = json.loads(row.get('linked_geometry') or 'null')
    if (not isinstance(raw, list) or len(raw) < 4 or not 1 <= len(boxes) <= 16
            or not all(type(v) in (int,float) and math.isfinite(v) for v in raw[:4])):
        return
    x,y,w,h = raw[:4]
    expected = [x,y,x+w,y+h]
    points = pose.get('keypoints') or []
    if (expected not in boxes or len(points) < 3
            or not all(isinstance(p,list) and len(p) >= 2 and
                       all(type(v) in (int,float) and math.isfinite(v) for v in p[:2]) for p in points[:3]) or
            sum(x <= points[i][0] < x+w and y <= points[i][1] < y+h
                for i in set(ref['support_indices']) & {0,1,2}) < 2):
        return
    left, top = ref['bounds'][:2]
    fraction = None
    for box in boxes:
        x1,y1,x2,y2 = map(round, box)
        if min(x2-x1, y2-y1) <= 0:
            return
        overlap = bits[max(0,y1-top):max(0,y2-top), max(0,x1-left):max(0,x2-left)]
        ratio = float(overlap.sum()) / ((x2-x1)*(y2-y1))
        if list(box) == expected and ratio >= .8 and fraction is None:
            fraction = ratio
        elif ratio >= .15:
            return
    return fraction


def _candidate(r):
    q = quality(r)
    mask = evidence(r)
    review = q.get('contact_review') or {}
    return (mask and mask['frame'] and mask['separated'] and mask['head'] >= 4 and mask['torso'] >= 3
            and r.get('face') and r.get('linked_geometry') and not r.get('face_person')
            and not q.get('source_gap') and q.get('mask_overlap_peak') in (None,0.)
            and (q.get('unverified_box_peak') or 0.) > 0
            and not review.get('signals') and not review.get('unresolved_peer_overlap')
            and not review.get('peer_head_hits') and not review.get('peer_only_joints')
            and not (review.get('peers') or {}).get('max_peer_core_hits'))


def _measure(db, pair, regions, room):
    masks, faces, counts = [], [], []
    for r in pair:
        pose = json.loads(r['geometry'])
        ref = pose['pose_refinement']
        if not _measured_crop(pose, ref):
            return
        x,y,u,v = ref['bounds']
        room -= 2048 + 3*(u-x)*(v-y)
        if room < 0:
            return
        mask = _read_mask(db, (r,ref,None))
        if mask is None:
            return
        face = _head(r, regions.get(r['cue'], ()), pose, ref, mask[1])
        if face is None:
            return
        faces.append(face)
        masks.append(mask)
        counts.append(ref['mask_pixels'])
    shared = _intersection(*masks)
    iou = shared / (sum(counts) - shared)
    if iou >= .70:
        return dict(iou=iou, minimum_face_occupancy=min(faces), witness_ids=[r['id'] for r in pair])


def collect(db, rows, regions, room):
    """Bound bitmap work to unambiguous adjacent views and release pixels here."""
    if not regions or room <= 0:
        return {}
    cues = defaultdict(list)
    for r in rows:
        if _candidate(r):
            cues[r['cue']].append(r)
    result = {}
    for cue, group in cues.items():
        following = cues.get(cue+1, ())
        if len(group) != 1 or len(following) != 1:
            continue
        a,b = group[0],following[0]
        if (not 0 < b['seconds'] - a['seconds'] <= 3
                or bool(a.get('face_rejected')) == bool(b.get('face_rejected'))
                or quality(a).get('frame_size') != quality(b).get('frame_size')):
            continue
        if proof := _measure(db, (a,b), regions, room):
            result[a['id']] = proof
    return result


def confirm(scene, pixels):
    cfg = scene.settings
    if (not pixels or max(cfg['min_support'], cfg['contact_birth_support']) > 2
            or not cfg.get('scene_match_bonus') or scene.window < 2):
        return
    for owner, group in scene.groups.items():
        if not 2 <= len(group) <= scene.window or owner in scene.protected:
            continue
        if len(group) > 2:
            # Do not let a new, face-rejected view invalidate a measured pair.
            # It may veto the pair but must never become its third witness.
            pair = [r for r in group if _candidate(r)]
            if (len(pair) != 2 or len({r['scan'] for r in group}) != 1
                    or len(independent(group, cfg)) != len(group)):
                continue
            if any(not _pending_view(scene, owner, r) for r in group if not _candidate(r)):
                continue
            group = pair
        a,b = sorted(group, key=lambda r:r['cue'])
        proof = pixels.get(a['id'])
        if (not proof or proof['witness_ids'] != [a['id'],b['id']] or len(independent(group,cfg)) != 2
                or any(not _candidate(r) or not scene.unclaimed(r) or (r['cue'],owner) in scene.reserved
                       or len(scene.by_cue[r['cue']]) > 16 for r in group)):
            continue
        decisions = [scene.decisions[r['id']] for r in group]
        if any(d.get('status') != 'provisional' or d.get('person') != owner
               or d.get('reason') != 'contact_birth_pending' for d in decisions):
            continue
        linked = [r for r in group if r.get('_face_vector') is not None]
        if len(linked) != 1:
            continue
        link = retained(linked[0], quality(linked[0]))
        if not link.get('confirmed') or link.get('reason') != 'same_frame_head_torso':
            continue
        score = scene.score(a, b)
        gap = score - max(scene.rival(a,b), scene.rival(b,a))
        if score >= scene.floor + max(.2, 2*scene.margin) and gap >= max(.15, 2*scene.margin):
            for d in decisions:
                accept(d, owner, 'mask_pixel_pair', mask_pixels_pair=dict(proof, score=score, margin=gap))


def _pending_view(scene, owner, row):
    d = scene.decisions[row['id']]
    q = quality(row)
    review = q.get('contact_review') or {}
    return (d.get('status') == 'provisional' and d.get('person') == owner
            and d.get('reason') == 'contact_birth_pending' and row.get('face') and row.get('face_rejected')
            and row.get('_face_vector') is None and scene.eligible(row) and scene.mask(row)['separated']
            and (row['cue'], owner) not in scene.reserved and len(scene.by_cue[row['cue']]) <= 16
            and q.get('source_gap') is False and q.get('pixel_digest')
            and not review.get('signals') and not review.get('unresolved_peer_overlap')
            and not review.get('peer_head_hits') and not review.get('peer_only_joints')
            and not (review.get('peers') or {}).get('max_peer_core_hits'))

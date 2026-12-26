"""Attach a single cut-off view only with an independent face outside its mask."""
import json

from .body_identity import independent, quality
from .foreground_fragments import clean_group
from .foreground_motion import frame_distance
from .foreground_occupancy import _measured_crop, _read_mask
from .foreground_profile import anchors
from .independent_evidence import unit


def outside(db, row, face, room, maximum):
    """Measure actual foreground pixels even if the two bounding boxes overlap."""
    pose = json.loads(row['geometry'])
    ref = pose.get('pose_refinement') or {}
    if not _measured_crop(pose, ref) or not face.get('geometry'):
        return False
    x, y, right, bottom = ref['bounds']
    if 2 * (right - x) * (bottom - y) > room:
        return False
    item = _read_mask(db, (row, ref, None))
    if not item:
        return False
    box = json.loads(face['geometry'])
    if not isinstance(box, list) or len(box) < 4:
        return False
    l, t, w, h = map(round, box[:4])
    if min(w, h) < 16:
        return False
    _, bits = item
    count = int(bits[max(0, t-y):max(0, t+h-y), max(0, l-x):max(0, l+w-x)].sum())
    return count <= maximum * w * h


def control(db, scene, query, near, config, room):
    """A separate face supplies context only, never the ID for the torso."""
    bank = anchors(db, [dict(id=r['scan']) for r in (query, near)], config, query['seconds'])
    def same_cue(r):
        return [f for f in bank.values() if f['scan'] == r['scan']
                and f['cue'] == r['cue'] - r.get('scene_offset', 0)]
    left, right = same_cue(query), same_cue(near)
    if len(left) != 1 or len(right) != 1:
        return
    a, b = left[0], right[0]
    known = {f['person'] for f in (a, b) if f['person']}
    if (len(known) != 1 or near['person'] in known or unit(a) == unit(b)
            or not any(r.get('face') == f['id'] and r.get('face_person') in known
                       for row, f in ((query, a), (near, b)) for r in scene.by_cue[row['cue']])):
        return
    value = scene.scores.face_similarity(a['_face_vector'], b['_face_vector'])
    if (value >= scene.guard.floor + max(.1, scene.margin)
            and outside(db, query, a, room, 0.) and outside(db, near, b, room, .15)):
        return dict(face_witnesses=[a['id'], b['id']], face=value)


def supported(scene, query, near):
    """Recheck the complete group against the missing endpoint."""
    owner = near['person']
    group = scene.groups[owner]
    if (not 3 <= len(group) <= 7 or not scene.eligible(near) or not scene.mask(near)['separated']
            or any(r['status'] != 'accepted' or r['scan'] != near['scan'] for r in group)
            or len(independent([query, *group], scene.settings)) != len(group) + 1
            or frame_distance(query, near) > 16 or not 0 < abs(near['seconds'] - query['seconds']) <= 3):
        return
    score = scene.score(query, near)
    margin = score - max(scene.rival(query, near), scene.rival(near, query))
    if score < scene.floor + max(.15, 2 * scene.margin) or margin < 2 * scene.margin:
        return
    reasons = {r['proof'].get('reason') for r in group}
    if reasons == {'body_scene_core', 'body_core_attachment'}:
        if (sum(r['role'] == 'anchor' for r in group) < 2
                or min(frame_distance(query, r) for r in group) > 8
                or not clean_group(scene, [*group, query])):
            return
    elif reasons == {'mask_pair_turn'}:
        # A truncated turn requires a separately verified third party and two
        # views on the opposite side. Never propagate a previous extension.
        turn = near['proof'].get('mask_turn') or {}
        if (len(group) != 3 or len(turn.get('witness_ids', ())) != 4
                or query['cue'] + 1 != near['cue'] or frame_distance(query, near) > 12
                or not scene.mask(query)['separated'] or scene.mask(query)['torso'] != 4
                or any(r['proof'].get('mask_turn') != turn for r in group)
                or not all(scene.guard.allows(query, [r]) for r in group)):
            return
    else:
        return
    return dict(score=score, margin=margin, adjacent=near['id'],
                witness_ids=sorted(r['id'] for r in group))


def isolated(row):
    q = quality(row)
    peak = q.get('mask_overlap_peak')
    if peak is not None:
        return peak == 0.
    # A sole detection has no pairwise mask measurement.
    review = q.get('contact_review') or {}
    return (q.get('detected_people') == 1 and q.get('box_overlap') == 0.
            and review.get('overlap') == 'none' and not review.get('signals')
            and (review.get('peers') or {}).get('total') == 0)


def extensions(db, scene, first, second, config, room, *, frozen=False):
    if not scene.settings.get('scene_match_bonus') or scene.settings['contact_max_people'] < 2:
        return
    boundary = second[0]['scene_offset']
    for single, other in ((first, second), (second, first)):
        if len({r['cue'] for r in single}) != 1 or single[0]['selected'] == frozen:
            continue
        for row in single:
            if (row['status'] != 'withheld' or row['person'] or row['face']
                    or row['proof'].get('reason') != 'body_anchor_keypoint_rules'
                    or not scene.eligible(row) or not isolated(row)):
                continue
            if db.execute('SELECT total FROM scans WHERE id=?', (row['scan'],)).fetchone()[0] != 1:
                continue
            for near in other:
                if (not near['person'] or near['status'] != 'accepted'
                        or {row['cue'], near['cue']} != {boundary - 1, boundary}):
                    continue
                proof = supported(scene, row, near)
                if proof and (context := control(db, scene, row, near, config, room)):
                    group = [row, *scene.groups[near['person']]]
                    yield 'mask_edge_support', [(near['person'], group)], dict(proof, **context)

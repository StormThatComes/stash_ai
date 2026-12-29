"""Reject a switch and, with separate evidence, resolve two distinct people."""
import json

from .body_identity import independent, quality
from .foreground_identity import change
from .foreground_motion import frame_distance
from .rf_instances import iou


def _bounds(row):
    box = json.loads(row['geometry']).get('bounds')
    if box and len(box) == 4 and box[0] < box[2] and box[1] < box[3]:
        return box


def _occupant(scene, source, target, floor):
    # A withheld torso may disprove a swap. It cannot grant an identity.
    options = []
    for peer in scene.by_cue[target['cue']]:
        if (peer is target or not scene.mask(peer) or not (box := _bounds(peer))
                or iou(_bounds(source), box) < .7 or iou(_bounds(target), box) > 0):
            continue
        value = scene.score(source, peer)
        if value >= floor and len(independent([source, peer], scene.settings)) == 2:
            options.append((peer['id'], value))
    if len(options) == 1:
        return options[0]


def _unreliable_jump(scene, a, b):
    """A competing match disproves uniqueness, never establishes an owner."""
    for r in (a, b):
        m = scene.mask(r)
        if (len(scene.by_cue[r['cue']]) < 3 or quality(r).get('source_gap') is not False
                or not m['frame'] or m['pixels'] >= .10 * m['frame'][0] * m['frame'][1]):
            return
    left, right = sorted((_bounds(a), _bounds(b)))
    if right[0] - left[2] < max(left[2] - left[0], right[2] - right[0]):
        return
    score = scene.score(a, b)
    for x, y in ((a, b), (b, a)):
        for peer in scene.by_cue[y['cue']]:
            if (peer is y or not scene.mask(peer) or not _bounds(peer) or iou(_bounds(peer), _bounds(y))
                    or len(independent([x, peer], scene.settings)) != 2):
                continue
            value = scene.score(x, peer)
            if value >= max(scene.floor + .10, score + scene.margin):
                return dict(witness_ids=[x['id'], y['id'], peer['id']], score=score, rival=value)


def veto(scene):
    """Withdraw the unsupported core as a unit. Never retain a synthetic majority."""
    for owner, group in scene.groups.items():
        if (owner in scene.protected or not 2 <= len(group) <= scene.window or
                any(not scene.unclaimed(r) or r.get('_face_vector') is not None
                    or scene.decisions[r['id']].get('person') != owner
                    or scene.decisions[r['id']].get('status') != 'accepted'
                    or not scene.mask(r) for r in group)):
            continue
        # A query that depends entirely on this core is not an independent
        # witness. It must neither suppress the check nor survive a veto.
        core = {r['id'] for r in group if scene.decisions[r['id']].get('reason') == 'body_scene_core'
                and scene.decisions[r['id']].get('role') == 'anchor'}
        if len(core) < 2:
            continue
        signature = None
        for row in group:
            if row['id'] in core:
                continue
            d = scene.decisions[row['id']]
            if (d.get('reason') != 'body_core_attachment' or d.get('role') != 'auxiliary'
                    or d.get('reference_count') != len(core)):
                break
            shown = set(d.get('witness_ids', ()))
            if shown != core:
                if len(core)<=8 or len(shown)!=8 or not shown <= core:
                    break
                from .config import digest
                signature = signature or digest(sorted(core))
                if d.get('witness_set_digest')!=signature:
                    break
        else:
            ordered = sorted((r for r in group if r['id'] in core), key=lambda r: r['cue'])
            _check_core(scene, group, ordered)


def _check_core(scene, group, ordered):
    for a, b in zip(ordered, ordered[1:]):
        if (b['cue'] != a['cue'] + 1 or not 0 < b['seconds'] - a['seconds'] <= 3
                or max(len(scene.by_cue[r['cue']]) for r in (a, b)) > 16
                or quality(a).get('view_shot') is None or quality(a)['view_shot'] != quality(b).get('view_shot')
                or frame_distance(a, b) > 10 or not _bounds(a) or not _bounds(b) or iou(_bounds(a), _bounds(b))):
            continue
        floor = max(.7, scene.floor, scene.score(a, b) + max(.15, 2 * scene.margin))
        left = _occupant(scene, a, b, floor)
        right = _occupant(scene, b, a, floor) if left else None
        if left and right:
            proof = dict(witness_ids=[a['id'], left[0], b['id'], right[0]], minimum=min(left[1], right[1]))
            reason = 'conflicting_body_positions'
        elif len(ordered) == 2 and (proof := _unreliable_jump(scene, a, b)):
            reason = 'ambiguous_background_motion'
        else:
            continue
        for r in group:
            change(scene.decisions[r['id']], None, reason, status='withheld', mask_positions=proof)
        break


def _candidate(row):
    from .foreground_identity import evidence
    q = quality(row)
    peer = q.get('contact_review') or {}
    return (not row.get('face_person') and row.get('_face_vector') is None
            and (not row.get('face') or row.get('face_rejected') == 'face_visibility_unmeasurable')
            and q.get('source_gap') is False and q.get('pixel_digest') and q.get('mask_overlap_peak') == 0
            and not peer.get('signals') and not peer.get('unresolved_peer_overlap')
            and not peer.get('peer_head_hits') and not peer.get('peer_only_joints')
            and not (peer.get('peers') or {}).get('max_peer_core_hits') and evidence(row) and _bounds(row))


def _isolated(row, faces, linked, room, db):
    """Check one rejected head above both measured shoulders. Never read a face vector."""
    import math
    from .foreground_occupancy import _measured_crop, _read_mask
    pose = json.loads(row['geometry'])
    ref = pose['pose_refinement']
    points = pose.get('keypoints') or []
    if (not isinstance(points, list) or not _measured_crop(pose, ref) or not {5, 6}.issubset(ref.get('support_indices', ()))
            or len(points) < 7 or type(ref.get('mask_score')) not in (int, float)
            or not .6 <= ref['mask_score'] <= 1):
        return
    x, y, u, v = ref['bounds']
    if 2048 + 3*(u-x)*(v-y) > room:
        return
    mask = _read_mask(db, (row, ref, None))
    if not mask:
        return
    for p in points[5:7]:
        if (not isinstance(p, list) or len(p) != 2 or any(type(c) not in (int, float) or not math.isfinite(c) for c in p)
                or not (x <= round(p[0]) < u and y <= round(p[1]) < v)
                or not mask[1][round(p[1])-y, round(p[0])-x]):
            return
    left, right = sorted(points[5:7])
    head = None
    for oid, raw, reason in faces:
        g = json.loads(raw)
        if (not isinstance(g, list) or len(g) < 4
                or any(type(n) not in (int, float) or not math.isfinite(n) for n in g[:4])):
            return
        a, b, w, h = g[:4]
        l, t, r, bottom = map(round, (a, b, a+w, b+h))
        if min(r-l, bottom-t) <= 0:
            return
        part = mask[1][max(0,t-y):max(0,bottom-y), max(0,l-x):max(0,r-x)]
        hit = float(part.sum()) / ((r-l)*(bottom-t))
        if hit < .15:
            continue
        if (head or hit < .8 or reason != 'face_visibility_unmeasurable'
                or row.get('face') not in (None, oid) or linked.get(oid, set()) - {row['id']}
                or not left[0] < a+w/2 < right[0] or bottom > min(left[1],right[1])):
            return
        head = oid
    if head:
        return head, mask


def collect(db, rows, room):
    """Retain compact measurements only for a possible reciprocal conflict."""
    from collections import defaultdict
    from .foreground_occupancy import _intersection
    if room < 4096:
        return []
    by_cue, linked = defaultdict(list), defaultdict(set)
    for r in rows:
        if r.get('face'):
            linked[r['face']].add(r['id'])
        if _candidate(r):
            by_cue[r['cue']].append(r)
    result = []
    for cue, left in by_cue.items():
        right = by_cue.get(cue+1, ())
        if not all(2 <= len(side) <= 16 and any(r.get('face') for r in side)
                   and any(not r.get('face') for r in side) for side in (left, right)):
            continue
        pairs = [(r, s) for r in left for s in right if bool(r.get('face')) != bool(s.get('face'))
                 and iou(_bounds(r), _bounds(s)) >= .7]
        if not 2 <= len(pairs) <= 16:
            continue
        faces = {r['cue']: list(db.execute(
            'SELECT id,geometry,rejected FROM observations WHERE scan=? AND cue=? LIMIT 33',
            (r['scan'], r['cue'] - r.get('scene_offset', 0)))) for r in (left[0], right[0])}
        if not all(2 <= len(f) <= 32 for f in faces.values()):
            continue
        for r, s in pairs:
            a = _isolated(r, faces[cue], linked, room // 2, db)
            b = _isolated(s, faces[cue+1], linked, room // 2, db) if a else None
            if a and b and a[0] != b[0]:
                common = _intersection(a[1], b[1])
                fraction = common / (int(a[1][1].sum()) + int(b[1][1].sum()) - common)
                if fraction >= .7:
                    if len(result) >= min(256, room // 1024):
                        return []
                    result.append((r['id'], s['id'], fraction, a[0], b[0]))
            del a, b
    return result


def contested(scene, a, b, direct):
    """Do not mint a second ID when an accepted body already supports both views."""
    floor = max(scene.floor, direct - max(.15, 2 * scene.margin))
    for other in scene.by_cue.values():
        for r in other:
            d = scene.decisions[r['id']]
            if (r['cue'] not in (a['cue'], b['cue']) and d.get('status') == 'accepted'
                    and d.get('person') and scene.score(a, r) >= floor and scene.score(b, r) >= floor):
                return True
    return False


def occupants(scene, record):
    """A veto is necessary but insufficient. Require two complete, unambiguous alternatives."""
    import uuid
    from .body_origins import physical_key
    from .foreground_identity import accept
    cfg = scene.settings
    pixels = record.get('occupant_pairs')
    if (not pixels or scene.window < 2 or not cfg.get('scene_match_bonus')
            or max(cfg['min_support'], cfg['contact_birth_support']) > 2):
        return
    rows = {r['id']: r for group in scene.by_cue.values() for r in group}
    pairs = {frozenset((a, b)): (fraction, u, v) for a, b, fraction, u, v in pixels}
    from collections import Counter
    pending, seen = [], set()
    for d in scene.decisions.values():
        if d.get('reason') != 'conflicting_body_positions':
            continue
        ids = d['mask_positions']['witness_ids']
        key = tuple(ids)
        if key in seen:
            continue
        seen.add(key)
        first, second = pairs.get(frozenset(ids[:2])), pairs.get(frozenset(ids[2:]))
        if not first or not second or len(set(first[1:]+second[1:])) != 4:
            continue
        group = [rows[k] for k in ids]
        decisions = [scene.decisions[r['id']] for r in group]
        reasons = ['conflicting_body_positions', 'body_anchor_keypoint_rules'] * 2
        if ([q['reason'] for q in decisions] != reasons or not all(scene.eligible(r) for r in group)
                or any(q.get('person') or q['status'] != 'withheld' for q in decisions)):
            continue
        plans = []
        for (a, b), measured in ((group[:2], first), (group[2:], second)):
            similarity = scene.score(a, b)
            gap = similarity - max(scene.rival(a, b), scene.rival(b, a))
            origin = physical_key(record, min((a, b), key=lambda r: r['cue']))
            owner = str(uuid.uuid5(uuid.NAMESPACE_URL, 'masked-occupant:' + origin))
            if (owner in scene.groups or owner in scene.protected or any((r['cue'], owner) in scene.reserved for r in (a, b))
                    or not similarity >= max(.7, scene.floor + .2) or not gap >= max(.15, 2 * scene.margin)
                    or contested(scene, a, b, similarity)):
                break
            plans.append((owner, (a, b), dict(witness_ids=[a['id'], b['id']], score=similarity,
                                             margin=gap, mask_iou=measured[0])))
        if len(plans) == 2 and plans[0][0] != plans[1][0]:
            pending.append(plans)
    used = Counter(r['id'] for plan in pending for _, pair, _ in plan for r in pair)
    owners = Counter(owner for plan in pending for owner, _, _ in plan)
    for plan in pending:
        if any(owners[k] > 1 or any(used[r['id']] > 1 for r in pair) for k, pair, _ in plan):
            continue
        for owner, pair, proof in plan:
            for r in pair:
                accept(scene.decisions[r['id']], owner, 'mask_distinct_occupants', mask_occupants=proof)

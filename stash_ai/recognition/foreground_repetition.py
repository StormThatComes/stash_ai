"""Recheck repeated upper-body silhouettes after the normal gallery pass."""
from collections import defaultdict
from itertools import combinations, product
import json
import math

from .body_identity import independent, quality
from .contact_face_evidence import retained
from . import foreground_shoulders as shoulders_only
from .foreground_clock import ordered as clock_order
from .foreground_motion import frame_distance
from .foreground_occupancy import _intersection, _measured_crop, _read_mask
from .foreground_pixel_cut import _regions
from .foreground_scenes import writable
from .mask_usage import uses


def _link(row):
    """Distinguish a border touch from a second face inside the subject."""
    q = quality(row)
    link = retained(row, q)
    upper = link.get('upper_body') or {}
    checks = upper.get('checks') or {}
    review = q.get('contact_review') or {}
    stages = review.get('stages') or {}
    if (row.get('_face_vector') is None or row.get('face_person') or not row.get('linked_geometry')
            or q.get('source_gap') is not False or q.get('query_only') or q.get('collection_failures')
            or not q.get('pixel_digest') or not q.get('frame_size')
            or not stages.get('validated') or not stages.get('final_mask')
            or review.get('signals') or review.get('risk') == 'corroborated'
            or review.get('peer_head_hits') or review.get('peer_only_joints')
            or review.get('unresolved_peer_overlap') or (review.get('peers') or {}).get('max_peer_core_hits')
            or (q.get('mask_overlap_peak') or 0.) > .01
            or link.get('competing_face') or upper.get('competing_face')
            or set(link.get('head_points', ())) != {0, 1, 2}
            or link.get('head_error', 1.) > .1
            or any(checks.get(k) != 'confirmed' for k in ('head', 'shoulders', 'faces'))):
        return
    pose = json.loads(row['geometry'])
    ref = pose.get('pose_refinement') or {}
    if (not _measured_crop(pose, ref) or not uses(pose, 'contact_confirmation')
            or not ref.get('mask_valid') or ref.get('mask_conflict')
            or not {5, 6}.issubset(ref.get('support_indices', ()))
            or (ref.get('foreign_prompt_hits') or 0) > 1):
        return
    peers = list(link.get('peers', ())) + list(upper.get('peers', ()))
    if any(p.get('competing_head') for p in peers):
        return
    contacts = [p for p in peers if p.get('reason') == 'peer_mask_contact']
    if (not contacts and link.get('confirmed') and link.get('reason') == 'same_frame_upper_body'
            and checks.get('mask') == 'confirmed'):
        return 'clean'
    if link.get('reason') != 'peer_mask_contact' or len(contacts) != 1:
        return
    peer, = contacts
    if (not peer.get('mask_available') or peer.get('competing_head') is not False
            or peer.get('face_fraction', 1.) >= .15 or peer.get('pose_fraction', 1.) >= .15):
        return
    if checks.get('mask') == 'confirmed' and peer.get('landmark_contact') is False:
        return 'edge'
    # Never count the disputed face as a witness. Its vector can still veto.
    return 'body_only'


def _pixels(db, group, room, *, shoulders=False):
    dual_support = 0
    boxes = _regions(db, group, limit=32)
    if not boxes:
        return
    masks = []
    minimum = occupancy = 1.
    for r in group:
        ref = json.loads(r['geometry'])['pose_refinement']
        x, y, u, v = ref['bounds']
        room -= 2048 + 3 * (u-x) * (v-y)
        if room < 0:
            return
        mask = _read_mask(db, (r, ref, None))
        raw = json.loads(r['linked_geometry'])
        if (not mask or not isinstance(raw, list) or len(raw) < 4
                or any(type(v) not in (int, float) or not math.isfinite(v) for v in raw[:4])):
            return
        if shoulders:
            count = shoulders_only.coverage(r, raw, mask[1], x, y)
            if not count:
                return
            dual_support += count == 2
        l, t, w, h = raw[:4]
        expected = [l, t, l+w, t+h]
        seen = False
        for box in boxes[r['cue']]:
            left, top, right, bottom = map(round, box)
            if right <= left or bottom <= top:
                return
            bits = mask[1][max(0, top-y):max(0, bottom-y), max(0, left-x):max(0, right-x)]
            frac = float(bits.sum()) / ((right-left)*(bottom-top))
            if box == expected and not seen and frac >= .8:
                occupancy = min(occupancy, frac)
                seen = True
            elif frac >= .15:
                return
        if not seen:
            return
        for index, (other, count) in enumerate(masks):
            shared = _intersection(mask, other)
            iou = shared / (count + ref['mask_pixels'] - shared)
            if iou < .6 or (index == len(masks) - 1 and iou < .7):
                return
            minimum = min(minimum, iou)
        masks.append((mask, ref['mask_pixels']))
    if shoulders and dual_support < len(group) - 1:
        return
    return dict(mask_iou=minimum, minimum_face_occupancy=occupancy)


def verify(db, scene, group, room):
    cfg = scene.settings
    if (not max(3, cfg['min_support'], cfg['contact_birth_support']) <= len(group) <= min(6, scene.window)
            or not cfg.get('scene_match_bonus') or len(independent(group, cfg)) != len(group)):
        return
    if any(not clock_order(a, b) for a, b in combinations(group, 2)):
        return
    for a, b in zip(group, group[1:]):
        if (b['cue'] != a['cue'] + 1 or not 0 < b['seconds'] - a['seconds'] <= 3
                or frame_distance(a, b) > 10):
            return
    links = [_link(r) for r in group]
    if not all(links):
        return shoulders_only.verify(db, scene, group, room)
    if ('clean' not in links or links.count('body_only') > 1
            or len(group) - links.count('body_only') < 3
            or len({r['face'] for r in group}) != len(group)):
        return
    scores, faces = [], []
    for a, b in combinations(group, 2):
        score = scene.score(a, b)
        if (score < max(.7, scene.floor + 2 * scene.margin)
                or score - max(scene.rival(a, b), scene.rival(b, a)) < max(.15, 2 * scene.margin)
                or not scene.guard.allows(a, [b]) or not scene.guard.allows(b, [a])):
            return
        scores.append(score)
    verified = [r for r, k in zip(group, links) if k != 'body_only']
    from .independent_evidence import unit
    units = [unit(dict(scan=r['scan'], seconds=r['seconds'], quality=r.get('face_quality') or '{}'))
             for r in verified]
    # Independence units can be scoped to a single scan. Cross-scan
    # evidence must not repeat either physical pixels or their saved unit.
    from .run_cache import metadata
    from .evidence_pixels import canonical_pixel
    fingerprints = set()
    for r in verified:
        quality_record = metadata(r.get('face_quality') or '{}')
        keys = {canonical_pixel(value) for name in (
            'evidence_pixel_sha256', 'evidence_independence_unit', 'evidence_crop_sha256')
                if isinstance(value := quality_record.get(name), str) and len(value) == 64}
        if fingerprints & keys:
            return
        fingerprints.update(keys)
    if len(set(units)) != len(verified):
        return
    for a, b in combinations(verified, 2):
        value = float(scene.scores.face_similarity(a['_face_vector'], b['_face_vector']))
        if value < scene.guard.floor + .15:
            return
        faces.append(value)
    if measured := _pixels(db, group, room):
        return dict(measured, witness_ids=[r['id'] for r in group], minimum=min(scores),
                    face_score=min(faces), face_witness_ids=[r['id'] for r in verified])


def prior_view(row):
    """Allow an accepted-only scan to reach the complete group check."""
    proof = row.get('proof') or {}
    return (row.get('status') == 'accepted' and row.get('role') == 'auxiliary'
            and proof.get('reference_scope') == 'scene' and not proof.get('global_merge')
            and proof.get('reason') in ('mask_repeated_upper_body', 'mask_shoulder_support')
            and row['id'] in (proof.get('mask_fragment') or {}).get('witness_ids', ()))


def plans(db, fragments, settings, scores, guard, room):
    """Compete whole provisional groups, including the case of one uncut scan."""
    # A busy shoulder search must not consume the face plan's candidate budget.
    for predicate, reason in ((_link, 'mask_repeated_upper_body'),
                              (shoulders_only.candidate, 'mask_shoulder_support')):
        yield from _plans(db, fragments, settings, scores, guard, room, predicate, reason)


def _plans(db, fragments, settings, scores, guard, room, predicate, reason):
    from .foreground_fragments import context_for, proposal
    candidates = []
    for scan, rows, reserved in fragments:
        if not scan['selected'] or scan['total'] > settings['contact_max_cues']:
            continue
        by_owner = defaultdict(list)
        for r in rows:
            if r.get('person'):
                by_owner[r['person']].append(r)
        groups = []
        for owner, group in by_owner.items():
            pending = all(r['status'] == 'provisional' and r['proof'].get('reason') in
                          ('body_scene_core', 'contact_birth_pending') for r in group)
            ids = {r['id'] for r in group}
            prior = all(prior_view(r)
                        and r['proof'].get('reason') == reason
                        and set((r['proof'].get('mask_fragment') or {}).get('witness_ids', ())) == ids for r in group)
            if (len(group) <= 6 and (pending or prior)
                    and all(not r['proof'].get('global_merge') and predicate(r) for r in group)
                    and writable(db, owner, scan['id'])):
                groups.append(sorted(group, key=lambda x: x['cue']))
        if groups:
            candidates.append(((scan, rows, reserved), groups))
    found = []
    budget = 2048
    for size in (1, 2, 3):
        if size == 3 and len(candidates) > 8:
            break
        for parts in combinations(candidates, size):
            budget -= math.prod(len(p[1]) for p in parts)
            if budget < 0:
                return
            ordered = sorted(parts, key=lambda p: min(r['seconds'] for r in p[0][1]))
            ctx = context_for([p[0] for p in ordered], settings, scores, guard)
            if not ctx:
                continue
            scene = ctx[0]
            rows = {r['id']: r for part in ctx[1:] for r in part}
            for pieces in product(*(p[1] for p in ordered)):
                group = [rows[r['id']] for piece in pieces for r in piece]
                if not 3 <= len(group) <= 6 or not all(scene.unclaimed(r) for r in group):
                    continue
                accepted = {r['person'] for r in group if r['status'] == 'accepted'}
                if len(accepted) > 1 or all(r['status'] == 'accepted' for r in group):
                    continue
                owner = next(iter(accepted), group[0]['person'])
                proof = verify(db, scene, group, room)
                if proof:
                    plan = proposal(db, scene, reason, [(owner, group)], proof)
                    if plan:
                        found.append(plan)
    # A shorter prefix must not compete with its own fully checked extension.
    for plan in found:
        if not any(plan[0] < other[0] for other in found):
            yield plan

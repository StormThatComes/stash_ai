"""Small, retained same-cue ownership proofs, measured before face fallback.

Masks corroborate measured anatomy; disjoint silhouettes alone never establish
ownership. No face landmark is copied into the pose by this module.
"""
import math
import numpy as np
from .contact_mask_path import ContactRegion, anatomical_paths
from .person_association import DEFAULT_HEAD_ERROR
from .mask_usage import uses, contact_disabled_settings

VERSION = 'same-cue-head-torso-v11-exclusive-head'
EXCLUSIVE_HEAD = 'same_frame_exclusive_head'
SHOULDER_HIP_MASK = 'same_frame_shoulder_hip_mask'
FACE_BASE_TORSO = 'same_frame_face_base_torso'
PEER_MASK_CONTACT = 'peer_mask_contact'
# Historical proofs retain the decision originally measured on their masks.
READABLE_VERSIONS = (VERSION, 'same-cue-head-torso-v10-shoulder-hip-mask', 'same-cue-head-torso-v9-face-base-measured-hips', 'same-cue-head-torso-v8-face-base', 'same-cue-head-torso-v7-peer-foreground', 'same-cue-head-torso-v6-local-peer-mask',
                     'same-cue-head-torso-v5-connected-contact-mask', 'same-cue-head-torso-v4-contact-mask-policy')
LIMITS = dict(head_error=DEFAULT_HEAD_ERROR, rival_margin=.12, min_torso_pixels=6.,
              head_projection_min=-.25, head_projection_max=1.25, head_lateral_ratio=.75,
              core_gap_pixels=4., mask_support=.8)


def _points(person):
    details = person.get('pose_refinement', {})
    borrowed = {i for i, _ in details.get('temporal_prompts', ())}
    if details.get('face_prompt'):
        borrowed.add(details['face_prompt'][0])
    visibility = person.get('keypoint_visibility')
    left, top, right, bottom = person['bounds']
    return {i: np.asarray(p, dtype=float) for i, p in enumerate(person.get('keypoints', ()))
            if i not in borrowed and len(p) == 2 and all(math.isfinite(v) for v in p)
            and left <= p[0] < right and top <= p[1] < bottom and min(p) >= 0
            and (visibility is None or visibility[i] >= .5)}


def head_pairs(face, points):
    """Yield every comparable original pose/face pair, including mismatches."""
    x, y, w, h = face.box
    for index, landmark in enumerate((2, 1, 0)):
        if index not in points or landmark >= len(face.landmarks):
            continue
        target = face.landmarks[landmark]
        if not (all(math.isfinite(v) for v in target) and x <= target[0] <= x+w and y <= target[1] <= y+h):
            continue
        error = math.dist(points[index], target) / min(w, h)
        yield index, points[index], target, error


def _head(face, points, head_error):
    aligned, errors = [], []
    for index, point, target, error in head_pairs(face, points):
        errors.append(error)
        if error <= head_error:
            aligned.append((index, point, target))
    independent = any(math.dist(a[1], b[1]) >= 1 and math.dist(a[2], b[2]) >= 1
                      for i, a in enumerate(aligned) for b in aligned[i+1:])
    return aligned, max(errors, default=None), independent


def _torso(points, head):
    indices = [i for i in (5, 6, 11, 12) if i in points]
    if 5 not in points or 6 not in points or len(indices) < 3:
        return None
    shoulder = (points[5]+points[6])/2
    hip = np.mean([points[i] for i in (11, 12) if i in points], axis=0)
    axis = shoulder-hip
    length = float(np.linalg.norm(axis))
    if length < LIMITS['min_torso_pixels']:
        return None
    delta = head-shoulder
    projection = float(delta @ axis / length**2)
    lateral = float(np.linalg.norm(delta-projection*axis))
    width = float(np.linalg.norm(points[5]-points[6]))
    lateral_limit = LIMITS['head_lateral_ratio']*max(width, length*.5)
    connected = LIMITS['head_projection_min'] <= projection <= LIMITS['head_projection_max'] and lateral <= lateral_limit
    return dict(points=[points[i] for i in indices], shoulder=shoulder, hip=hip,
                connected=connected, head_projection=projection, head_lateral=lateral/length,
                head_lateral_limit=lateral_limit/length)


def _separated(first, second):
    a, b = np.asarray(first), np.asarray(second)
    # A small gap between core rectangles is independent of oversized leg boxes.
    gap = LIMITS['core_gap_pixels']
    return bool(np.any(a.max(axis=0)+gap < b.min(axis=0)) or np.any(b.max(axis=0)+gap < a.min(axis=0)))


def _mask(person, cache):
    if not uses(person, 'contact_confirmation'):
        return None
    key = id(person)
    if key not in cache:
        from .body_overlap import foreground_mask
        try:
            cache[key] = foreground_mask(person)
        except (ValueError, TypeError):
            cache[key] = None
    return cache[key]


def _coverage(person, mask, points):
    left, top, right, bottom = person['bounds']
    return sum(bool(mask[int(y-top), int(x-left)]) if left <= x < right and top <= y < bottom else False
               for x, y in points)/len(points)


def _face_landmarks(face):
    """All five landmarks corroborate a mask; they never add pose votes."""
    x, y, w, h = face.box
    if len(face.landmarks) != 5:
        return None
    if any(len(p) != 2 or not all(math.isfinite(v) for v in p)
           or not (x <= p[0] <= x+w and y <= p[1] <= y+h) for p in face.landmarks):
        return None
    return np.asarray(face.landmarks, dtype=float)


def peer_masks(region, person, people, cache):
    """Record each competing mask against the candidate in source coordinates."""
    peers = []
    for index, peer in enumerate(people):
        if peer is person:
            continue
        bounds = peer['bounds']
        separated = not region.intersects_box(bounds)
        evidence = dict(person_index=index, local_box_separated=separated,
                        disabled_mask_settings=contact_disabled_settings(peer))
        peers.append(evidence)
        if separated:
            evidence['reason'] = 'separated_peer_box'
            continue
        mask = _mask(peer, cache)
        evidence['mask_available'] = mask is not None
        if mask is None:
            evidence['reason'] = 'peer_mask_unavailable'
            continue
        face_pixels, pose_pixels = region.mask_hits(bounds, mask[0])
        evidence.update(reason=PEER_MASK_CONTACT if face_pixels or pose_pixels else 'peer_mask_clear',
                        face_pixels=face_pixels, pose_pixels=pose_pixels, pose_radius_pixels=region.radius)
    return peers


def _needs_torso_mask(core, head, peer):
    bounds = peer['bounds']
    if _separated(core, [bounds[:2], bounds[2:]]):
        return False
    other = _points(peer)
    torso = _torso(other, head)
    if torso is None:
        return True
    peer_core = torso['points'] + [other[i] for i in (0, 1, 2) if i in other]
    return not _separated(core, peer_core)


def _full_body(face, person, people, *, face_id, faces, mask_cache, head_error):
    """Use all detected peers, including rejected/maskless poses, before storage."""
    result = dict(version=VERSION, face=face_id, confirmed=False, reason='insufficient_head_points',
                  head_points=[], peers=[], thresholds=dict(LIMITS, head_error=head_error),
                  disabled_mask_settings=contact_disabled_settings(person))
    points = _points(person)
    aligned, error, independent = _head(face, points, head_error)
    result.update(head_points=[i for i, _, _ in aligned], head_error=error)
    if not independent:
        return result
    if error > head_error:
        result['reason'] = 'head_landmark_mismatch'
        return result
    head = np.mean([p for _, p, _ in aligned], axis=0)
    torso = _torso(points, head)
    result['torso_points'] = [i for i in (5,6,11,12) if i in points]
    result['reason'] = 'insufficient_torso_points'
    if torso is None:
        return result
    result.update(head_projection=torso['head_projection'], head_lateral=torso['head_lateral'],
                  head_lateral_limit=torso['head_lateral_limit'])
    result['reason'] = 'head_torso_mismatch'
    if not torso['connected']:
        return result
    for other in faces:
        if other is face:
            continue
        _, rival_error, strong = _head(other, points, head_error)
        if strong and rival_error-error < LIMITS['rival_margin']:
            result['reason'] = 'competing_face_claim'
            return result
    if person.get('pose_refinement', {}).get('mask_conflict'):
        result['reason'] = 'mask_conflict'
        return result
    head_points = [p for _, p, _ in aligned]
    landmarks = _face_landmarks(face)
    targets = landmarks if landmarks is not None else [target for _, _, target in aligned]
    shoulders = [points[5], points[6]]
    paths = anatomical_paths(head, shoulders, [*head_points, *targets])
    region = ContactRegion(face.box, paths)
    peers = result['peers'] = peer_masks(region, person, people, mask_cache)
    if any(p['reason'] == PEER_MASK_CONTACT for p in peers):
        result['reason'] = PEER_MASK_CONTACT
        return result

    # As before, separated torso geometry is sufficient on its own. When cores
    # cannot be separated geometrically, corroborate this candidate on its own mask.
    core = head_points + torso['points']
    if any(_needs_torso_mask(core, head, peer) for peer in people if peer is not person):
        own = _mask(person, mask_cache)
        if own is None:
            result['reason'] = 'masks_disabled' if not uses(person, 'contact_confirmation') else 'own_mask_unavailable'
            return result
        probes = core + [a+(b-a)*t for a, b in ((head, torso['shoulder']), (torso['shoulder'], torso['hip']))
                         for t in (.25, .5, .75)]
        result['own_mask_support'] = _coverage(person, own[0], probes)
        if result['own_mask_support'] < LIMITS['mask_support']:
            result['reason'] = 'insufficient_own_torso_mask_support'
            return result
        part = region.component(person['bounds'], own[0], shoulders[0])
        if part is None or not all(part.contains(p) for p in [*head_points, *shoulders]):
            result['reason'] = 'disconnected_head_shoulder'
            return result
    result.update(confirmed=True, reason='same_frame_head_torso')
    return result


def measure(face, person, people, *, face_id, faces=(), mask_cache=None, head_error=DEFAULT_HEAD_ERROR):
    """Keep the full-body proof and independently evaluate a masked upper body."""
    cache = {} if mask_cache is None else mask_cache
    result = _full_body(face, person, people, face_id=face_id, faces=faces, mask_cache=cache, head_error=head_error)
    result['full_body_reason'] = result['reason']
    if result['confirmed']:
        return result
    from .contact_upper_body import measure as upper_body
    upper = upper_body(face, person, people, faces=faces, mask_cache=cache, head_error=head_error,
                        full_body_reason=result['reason'])
    result['upper_body'] = upper
    if upper['reason'] == PEER_MASK_CONTACT:
        result['reason'] = PEER_MASK_CONTACT
    elif upper['confirmed']:
        if result['reason'] in ('head_landmark_mismatch', 'competing_face_claim', 'mask_conflict', PEER_MASK_CONTACT):
            return result
        if upper['reason'] == FACE_BASE_TORSO:
            # Only replace a lateral failure on the same measured torso. A hip
            # excluded by the upper-body ownership check can change that axis.
            hips = [i for i in result.get('torso_points', ()) if i in (11, 12)]
            if result['reason'] != 'head_torso_mismatch' or hips != upper['face_base_torso']['hip_points']:
                return result
        elif result['reason'] == 'head_torso_mismatch':
            return result
        result.update(confirmed=True, reason=upper['reason'])
    return result


def retained(row, quality):
    proof = quality.get('contact_face_evidence')
    if not isinstance(proof, dict) or proof.get('version') not in READABLE_VERSIONS:
        return dict(confirmed=False, reason='same_frame_evidence_unavailable')
    if proof.get('face') != row.get('face') or row.get('_contact_correction'):
        return dict(confirmed=False, reason='linked_face_changed')
    if quality.get('query_only') or row.get('face_rejected'):
        return dict(confirmed=False, reason='query_only_or_rejected_face')
    return proof

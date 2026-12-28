"""Conservative same-cue checks for faces sharing a person rectangle."""
from itertools import combinations
import math

import numpy as np

from .contact_face_evidence import _coverage, _face_landmarks, _mask
from .contact_mask_path import ContactRegion, anatomical_paths
from .contact_upper_body import _anatomy
from .face_pose_points import head_match, pose_points


def _center(face):
    x, y, w, h = face.box
    return x + w/2, y + h/2


def _inside(point, bounds):
    x, y = point
    left, top, right, bottom = bounds
    return left <= x < right and top <= y < bottom


def _face_fraction(region, bounds, mask):
    left, top, right, bottom = region.face
    hits, _ = region.mask_hits(bounds, mask)
    return hits / ((right-left)*(bottom-top))


def connected_head(face, person, people, points, masks):
    """Require a validated local path, not just landmarks somewhere in a silhouette."""
    details = person.get('pose_refinement', {})
    if (not details.get('mask_valid') or details.get('mask_conflict')
            or details.get('pose_ownership_blocked') or details.get('rf_pose', {}).get('merged_signal')
            or not all(i in points for i in range(7))):
        return None
    marks = _face_landmarks(face)
    if marks is None:
        return None
    head = np.mean([points[i] for i in range(3)], axis=0)
    if _anatomy(points, head, min(face.box[2:]))[1] != 'confirmed':
        return None
    own = _mask(person, masks)
    if own is None:
        return None
    mask, _ = own
    bounds = person['bounds']
    targets = [_center(face), *marks, *(points[i] for i in range(7))]
    if _coverage(person, mask, targets) != 1:
        return None
    for other in people:
        if other is not person:
            rival = pose_points(other, count=5)
            if rival and _coverage(person, mask, list(rival.values())):
                return None
    paths = anatomical_paths(head, [points[5], points[6]], targets)
    region = ContactRegion(face.box, paths)
    coverage = _face_fraction(region, bounds, mask)
    if coverage < .80:
        return None
    part = region.component(bounds, mask, head)
    if part is None or not all(part.contains(point) for point in targets):
        return None
    return coverage


def _outside_neighbour(face, neighbour, person, people, masks, head_error):
    """A clipped edge of the bystander's box is OK, a single landmark is not."""
    points = pose_points(person)
    aligned, error, independent = head_match(face, points, head_error)
    if len(aligned) != 3 or not independent or error > head_error:
        return None
    other = _face_landmarks(neighbour)
    own = _mask(person, masks)
    if other is None or own is None:
        return None
    mask, _ = own
    bounds = person['bounds']
    region = ContactRegion(neighbour.box, [])
    if (_coverage(person, mask, [_center(neighbour), *other])
            or not region.face_edge_only(bounds, mask)):
        return None
    foreign = _face_fraction(region, bounds, mask)
    if foreign > .05:
        return None
    fraction = connected_head(face, person, people, points, masks)
    if fraction is not None:
        return dict(reason='outside_mask_neighbour', face_fraction=fraction,
                    neighbour_fraction=foreign, head_error=error)


def merged_heads(rows, faces, people, matches, choices, masks, head_error):
    """Preserve the two-head veto unless exactly one assigned head owns the mask."""
    merged, proofs = set(), {}
    distinct = False
    if not people or len(rows) < 2:
        return merged, distinct, proofs
    accepted = [i for i, row in enumerate(rows) if row['rejected'] is None]
    for a, b in combinations(accepted, 2):
        centers = _center(faces[a]), _center(faces[b])
        if math.dist(*centers) < max(4., .7*max(min(faces[i].box[2:]) for i in (a, b))):
            continue
        distinct = True
        if matches[a] is not None and matches[b] is not None and matches[a] != matches[b]:
            continue
        # A second available box can explain an unassigned head.
        lanes = [i for i, p in enumerate(people) if any(_inside(c, p['bounds']) for c in centers)]
        if len(lanes) != 1:
            continue
        index = lanes[0]
        person = people[index]
        if (not all(_inside(c, person['bounds']) for c in centers)
                or any(matches[i] not in (None, index) for i in (a, b))):
            continue
        owner, peer = (a, b) if matches[a] == index else (b, a)
        if (matches[owner] == index and matches[peer] is None
                and choices[owner] == [index] and not choices[peer]
                and sum(index in candidates for candidates in choices) == 1):
            proof = _outside_neighbour(faces[owner], faces[peer], person, people, masks, head_error)
            if proof:
                proofs[index] = dict(proof, neighbour=rows[peer]['id'])
                continue
        merged.add(index)
    return merged, distinct, proofs

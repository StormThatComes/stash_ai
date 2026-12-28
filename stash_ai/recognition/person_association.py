"""Geometry-only face/pose association, shared by inference and audit reasons."""
from contextlib import contextmanager
from contextvars import ContextVar
import math

DEFAULT_HEAD_ERROR = .20
RIVAL_MARGIN = .12
VERSION = "contact-head-ownership-v22"

_version = ContextVar("face_pose_association_version",default=VERSION)


@contextmanager
def previous_version(version):
    token = _version.set(version)
    try:
        yield
    finally:
        _version.reset(token)


def head_error_limit(config):
    """The legacy limit also applies to historical snapshots without this setting."""
    if config is None:
        return DEFAULT_HEAD_ERROR
    return config.data.get('sapiensid', {}).get('max_head_landmark_error', DEFAULT_HEAD_ERROR)


def policy(config=None, *, version=None):
    """Version the gates in retained evidence as well as model provenance."""
    limit = head_error_limit(config)
    version = version or _version.get()
    # Historical contracts include their original partial-box distance.
    override = {} if limit == DEFAULT_HEAD_ERROR else {'max_head_landmark_error': limit}
    configurable = (VERSION, "contact-head-ownership-v21", "contact-head-ownership-v20",
                    "contact-head-ownership-v19", "contact-head-ownership-v18", "contact-head-ownership-v17")
    return dict(**override, version=version, containment_tolerance=.05,
                min_partial_face_coverage=.5, min_head_landmarks=2, max_head_distance=limit if version in configurable else .15)


def _visibility(person, index):
    values = person.get('keypoint_visibility')
    return 1. if values is None else float(values[index])


def association_rejection(face, person, head_error=DEFAULT_HEAD_ERROR):
    """Keep the contained-face path; rescue partial boxes with aligned landmarks.

    Distances use original cue coordinates and the shorter face-box side.
    Pose points have already passed confidence/presence/visibility filtering.
    Never swap eyes or pick the nearest point: COCO nose/left-eye/right-eye
    map to YuNet/SCRFD landmark indices 2/1/0, respectively.
    """
    settings = policy()
    x, y, w, h = face.box
    left, top, right, bottom = person['bounds']
    tolerance = settings['containment_tolerance'] * min(w, h)
    contained = (left-tolerance <= x and top-tolerance <= y and
                 right+tolerance >= x+w and bottom+tolerance >= y+h)
    if not contained:
        overlap = max(0, min(x+w, right)-max(x, left)) * max(0, min(y+h, bottom)-max(y, top))
        if overlap < settings['min_partial_face_coverage'] * w * h:
            return 'face_outside_person_box'
    from .face_pose_points import head_pairs, pose_points
    head = pose_points(person, count=3)
    if not head:
        return 'no_valid_head_keypoints'
    if not any(x <= px <= x+w and y <= py <= y+h for px, py in head.values()):
        return 'head_keypoints_outside_face'
    pairs = list(head_pairs(face, head))
    if not contained and len(pairs) < settings['min_head_landmarks']:
        return 'insufficient_head_landmarks'
    if any(error > head_error for _, _, _, error in pairs):
        return 'head_landmark_mismatch'
    if not contained and any(math.dist(a[1], b[1]) < 1 or math.dist(a[2], b[2]) < 1
                             for i, a in enumerate(pairs) for b in pairs[i+1:]):
        return 'insufficient_head_landmarks'
    return None


def confirmed_in_contact(face, person, people, head_error=DEFAULT_HEAD_ERROR):
    x,y,w,h = face.box
    # A peer must encroach on the head to challenge ownership of this face.
    left, top, right, bottom = x,y,x+w,y+h
    contact = any(min(right, p['bounds'][2]) > max(left, p['bounds'][0]) and
                  min(bottom, p['bounds'][3]) > max(top, p['bounds'][1])
                  for p in people if p is not person)
    if not contact:
        return True
    from .face_pose_points import head_match, pose_points
    _, error, independent = head_match(face, pose_points(person, count=3), head_error)
    return independent and error <= head_error


def resolve(faces, people, choices, head_error=DEFAULT_HEAD_ERROR):
    """Resolve competing head claims using a global assignment with abstention."""
    from collections import Counter
    from .contact_face_evidence import measure
    from .face_pose_points import head_pairs, pose_points
    from .mask_usage import uses
    masks = {}
    def supported(face, index):
        person = people[index]
        if confirmed_in_contact(face, person, people, head_error):
            return True
        if not person.get('pose_refinement', {}).get('overlap_mask') or not uses(person,'contact_confirmation'):
            return False
        proof = measure(face, person, people, face_id=None, faces=faces, mask_cache=masks, head_error=head_error)
        return proof['confirmed'] and proof.get('upper_body', {}).get('confirmed', False)
    choices = [[p for p in candidates if supported(face,p)]
               for face,candidates in zip(faces,choices)]
    usage = Counter(p for candidates in choices for p in candidates)
    matches = [c[0] if len(c) == 1 and usage[c[0]] == 1 else None for c in choices]
    contested = [i for i, c in enumerate(choices) if c and matches[i] is None]
    if not contested:
        return matches
    import numpy as np
    from scipy.optimize import linear_sum_assignment
    owners = sorted({p for i in contested for p in choices[i]})
    columns = {p: j for j, p in enumerate(owners)}
    weights = np.zeros((len(contested), len(owners) + len(contested)))
    for row, i in enumerate(contested):
        face = faces[i]
        for p in choices[i]:
            pairs = list(head_pairs(face, pose_points(people[p], count=3)))
            distances = [error for _, _, _, error in pairs]
            if len(distances) >= 2 and max(distances) <= head_error:
                visibility = [_visibility(people[p], index) for index, _, _, _ in pairs]
                weights[row, columns[p]] = 1 - np.average(distances, weights=visibility)
    rows, cols = linear_sum_assignment(weights, maximize=True)
    total = weights[rows, cols].sum()
    for row, col in zip(rows, cols):
        score = weights[row, col]
        if score <= 0:
            continue
        weights[row, col] = 0
        other_rows, other_cols = linear_sum_assignment(weights, maximize=True)
        if total - weights[other_rows, other_cols].sum() >= RIVAL_MARGIN:
            matches[contested[row]] = owners[col]
        weights[row, col] = score
    return matches

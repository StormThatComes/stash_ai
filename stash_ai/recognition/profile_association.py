"""Last resort for a side view with a coherent offset and an isolated measured head."""
import numpy as np

from .contact_face_evidence import _face_landmarks
from .contact_mask_path import ContactRegion
from .face_mask_ownership import connected_head
from .face_pose_points import head_pairs, pose_points
from .person_association import DEFAULT_HEAD_ERROR


def _profile_offset(face, points):
    """Compare the directed eye axes and three original displacement vectors."""
    marks = _face_landmarks(face)
    if marks is None:
        return None
    x, y, w, h = face.box
    scale = min(w, h)
    pairs = list(head_pairs(face, points))
    if len(pairs) != 3 or any(not (x <= p[0] < x+w and y <= p[1] < y+h)
                              for _, p, _, _ in pairs):
        return None
    errors = [distance for _, _, _, distance in pairs]
    # One direct anchor must remain. Do not forgive arbitrary outliers.
    if min(errors) > DEFAULT_HEAD_ERROR or max(errors) > 1/3:
        return None
    right, left, nose = marks[:3]
    axis = left - right
    pose_axis = points[1] - points[2]
    span, pose_span = np.linalg.norm(axis), np.linalg.norm(pose_axis)
    if min(span, pose_span) < max(2., .1*scale) or axis @ pose_axis < .85*span*pose_span:
        return None
    normal = np.array([-axis[1], axis[0]]) / span
    if ((nose-right) @ normal < 1 or (points[0]-points[2]) @ normal < 1
            or min((corner-nose) @ normal for corner in marks[3:]) < 1):
        return None
    # In a strong profile the nose projects beyond one end of the eye segment.
    # All three pose offsets must point back towards the other eye.
    projection = float((nose-right) @ axis / (span*span))
    if 0 <= projection <= 1:
        return None
    shifts = np.asarray([point-target for _, point, target, _ in pairs])/scale
    direction = axis/span if projection < 0 else -axis/span
    if np.any(shifts @ direction <= .5*np.linalg.norm(shifts, axis=1)):
        return None
    residual = float(np.linalg.norm(shifts-shifts.mean(axis=0), axis=1).max())
    if residual > .12:
        return None
    return dict(reason='masked_profile_offset', head_error=max(errors),
                residual=residual, nose_projection=projection)


def profile_match(face, person, faces, people, masks):
    """Called only for head_landmark_mismatch after ordinary candidates ran out."""
    details = person.get('pose_refinement', {})
    if not details.get('overlap_mask') or (len(people) > 1 and not details.get('separated')):
        return None
    left, top, right, bottom = person['bounds']
    x, y, w, h = face.box
    if not (left <= x and top <= y and x+w <= right and y+h <= bottom):
        return None
    # Include rejected detections. No overlapping person box at the head and
    # no other face in the target box, even if a competitor has no landmarks.
    region = ContactRegion(face.box, [])
    if any(p is not person and region.intersects_box(p['bounds']) for p in people):
        return None
    if any(f is not face and ContactRegion(f.box, []).intersects_box(person['bounds']) for f in faces):
        return None
    points = pose_points(person)
    proof = _profile_offset(face, points)
    if proof is not None:
        fraction = connected_head(face, person, people, points, masks)
        if fraction is not None:
            return dict(proof, face_fraction=fraction)

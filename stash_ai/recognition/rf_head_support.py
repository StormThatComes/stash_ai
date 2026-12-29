"""Conservative checks for head retries on overlapping or partial bodies."""
import math

import numpy as np

from .contact_face_evidence import measure
from .contact_mask_path import ContactRegion, PAIRED_HEAD_ERROR
from .limb_selection import View
from .mask_usage import uses
from .person_geometry import unpack_mask


def decoded(record, index, masks):
    """The record index is only meaningful within this single prediction."""
    if index not in masks:
        l,t,r,b = record['bounds']
        masks[index] = unpack_mask(record['overlap_mask'], r-l, b-t)
    return masks[index]


def owner(records, face, masks=None):
    """Require one foreground owner. A box alone is neither a claim nor a clearance."""
    x,y,w,h = face.box
    center = (x+w/2, y+h/2)
    owners = [i for i, record in enumerate(records)
              for l,t,r,b in (record['bounds'],) if l <= center[0] < r and t <= center[1] < b]
    if len(owners) == 1:
        return owners[0], []
    if masks is None:
        masks = {}
    region = ContactRegion(face.box, [])
    candidate = None
    rivals = []
    for i in owners:
        record = records[i]
        if (not record.get('mask_valid') or record.get('mask_conflict')
                or not record.get('overlap_mask') or not uses(record, 'contact_confirmation')):
            return None, []
        box = record['bounds']
        l,t = box[:2]
        mask = decoded(record, i, masks)
        if not mask.any():
            return None, []
        if mask[math.floor(center[1])-t, math.floor(center[0])-l]:
            if candidate is not None:
                return None, []
            candidate = i
        else:
            if region.mask_hits(box, mask)[0]:
                return None, []
            rivals.append((box, mask))
    return candidate, rivals


def visible(view, box, output):
    """A surviving output joint must be respected even if prompt flip checks fail."""
    l,t,r,b = box
    xy = view.points
    keep = ((view.scores > output['min_keypoint_score'])
            & (xy >= [l,t]).all(axis=1) & (xy < [r,b]).all(axis=1))
    for channel in ('presence', 'visibility'):
        if output['min_' + channel] > 0:
            keep &= view.prediction[2][channel][view.index] > output['min_' + channel]
    return keep


def confirmed(row, index, face, faces, trial, joints, own, output):
    """Check both exclusive anchors and the actual outgoing body, with all its peers."""
    people = []
    for j, record in enumerate(row[3]):
        base = View(row[:3], j)
        keep = visible(base, record['bounds'], output)
        points = np.where(keep[:,None], base.points, -1.)
        visibility = row[2]['visibility'][j].copy()
        if j == index:
            points[joints] = trial.points[joints]
            visibility[joints] = trial.prediction[2]['visibility'][trial.index, joints]
        people.append(dict(bounds=record['bounds'], pose_refinement=record,
                           keypoints=points, keypoint_visibility=visibility))
    person = people[index]
    retained = person['keypoints']
    mask_cache = {}
    for allowed in (own, None):
        if allowed is not None:
            allowed = allowed.copy()
            allowed[joints] = True
            person['keypoints'] = np.where(allowed[:,None], retained, -1.)
        else:
            person['keypoints'] = retained
        proof = measure(face, person, people, face_id=None, faces=faces,
                        mask_cache=mask_cache, head_error=PAIRED_HEAD_ERROR)
        if not proof['confirmed']:
            return False
    return True


def brackets(face, view, valid):
    """COCO left and right ears must extend beyond their respective eyes."""
    if not valid[3:7].all():
        return False
    right, left = np.asarray(face.landmarks[:2])
    axis = left - right
    return (np.dot(view.points[3] - left, axis) > 0
            and np.dot(view.points[4] - right, axis) < 0)


def repeated_ears(face, base, trial, own, measured, scale):
    return (brackets(face, base, own) and brackets(face, trial, measured)
            and max(np.linalg.norm(base.points[3:5] - trial.points[3:5], axis=1))
            <= PAIRED_HEAD_ERROR * scale)


def consistent_hip(box, mask, base, trial, stable, joint, scale):
    """Bound a single hip by the body reference radius, never by a distant box alone."""
    from .limb_selection import REFERENCE_FRACTION
    from .mask_cleanup import inside

    elbow = joint - 4
    if not {5, 6, elbow, elbow + 2}.issubset(stable):
        return False
    start, end = base.points[joint], trial.points[joint]
    distance = math.dist(start, end)
    if distance > min(scale, math.dist(box[:2], box[2:]) * REFERENCE_FRACTION):
        return False
    path = np.linspace(start, end, math.ceil(distance) + 1)
    return inside(mask, path - box[:2]).all()

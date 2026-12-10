"""Original pose measurements shared by face association and its retained evidence."""
import math

import numpy as np


def point_conflicts(person):
    details = person.get('pose_refinement', {})
    result = {i:state for i,state in enumerate(person.get('keypoint_states', ()))
              if state in ('occluded','conflicted','unavailable','recovered')}
    for key in ('joint_ownership_withheld','withheld_rival_joints','mask_ownership_withheld'):
        result.update((i,'point_ownership_conflict') for i in details.get(key, ()))
    contested = details.get('point_exclusions', {}).get('near_peer', 0)
    result.update((i,'point_ownership_conflict') for i in range(17) if contested & (1 << i))
    return result


def pose_points(person, *, count=None, include_contested=False):
    details = person.get('pose_refinement', {})
    borrowed = {i for i, _ in details.get('temporal_prompts', ())}
    if details.get('face_prompt'):
        borrowed.add(details['face_prompt'][0])
    if not include_contested:
        borrowed.update(point_conflicts(person))
    visibility = person.get('keypoint_visibility')
    left, top, right, bottom = person['bounds']
    return {i: np.asarray(p, dtype=float) for i, p in enumerate(person.get('keypoints', ())[:count])
            if i not in borrowed and len(p) == 2 and all(math.isfinite(v) for v in p)
            and left <= p[0] < right and top <= p[1] < bottom and min(p) >= 0
            and (visibility is None or i < len(visibility) and math.isfinite(visibility[i]) and visibility[i] >= .5)}


def head_pairs(face, points):
    """Yield every comparable original pose/face pair, including mismatches."""
    x, y, w, h = face.box
    landmarks = getattr(face, 'landmarks', ())
    for index, landmark in enumerate((2, 1, 0)):
        if index not in points or landmark >= len(landmarks):
            continue
        target = landmarks[landmark]
        if not (len(target) == 2 and all(math.isfinite(v) for v in target) and x <= target[0] <= x+w and y <= target[1] <= y+h):
            continue
        error = math.dist(points[index], target) / float(min(w, h))
        yield index, points[index], target, error


def head_match(face, points, head_error):
    aligned, errors = [], []
    for index, point, target, error in head_pairs(face, points):
        errors.append(error)
        if error <= head_error:
            aligned.append((index, point, target))
    independent = any(math.dist(a[1], b[1]) >= 1 and math.dist(a[2], b[2]) >= 1
                      for i, a in enumerate(aligned) for b in aligned[i+1:])
    return aligned, max(errors, default=None), independent

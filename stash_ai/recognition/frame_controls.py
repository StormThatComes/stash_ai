"""Anonymous source locators, independent of downstream pose and mask changes."""
import json
import math

from .fragmentation_records import key


def box(values):
    if (isinstance(values, (tuple, list)) and len(values) == 4
            and all(type(v) in (float, int) and math.isfinite(v) for v in values)
            and values[2] > values[0] and values[3] > values[1]):
        return [float(v) for v in values]


def control(scan, row, person, quality):
    refinement = person.get('pose_refinement') or {}
    detector = box(refinement.get('detector_bounds') if refinement else person.get('bounds'))
    points = person.get('keypoints')
    pose = key('j', json.dumps(points, separators=(',', ':'))) if points else None
    crop = box(person.get('bounds'))
    # A changed silhouette can move the input without changing its area.
    signature = quality.get('pixel_digest')
    return dict(detector=detector, pose=pose, crop=key('c', crop) if crop else None,
                pixels=key('x', signature), frame=frame(scan, row))


def frame(scan, row):
    return key('f', (scan['scene'], scan['input_sha'], row['cue'], float(row['seconds'])))

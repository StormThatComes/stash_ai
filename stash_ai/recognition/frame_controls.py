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


def source_frames(db, scan):
    """One bounded manifest read per scan. Never export sheet URLs or rectangles."""
    row = db.execute('SELECT manifest FROM scans WHERE id=?',(scan['id'],)).fetchone()
    manifest = json.loads(row[0]) if row and row[0] else {}
    if not isinstance(manifest,dict):
        return {}
    sheets = dict(manifest.get('sheets') or ())
    by_cue = manifest.get('cue_sheets') or []
    result = {}
    for i,entry in enumerate(manifest.get('cues') or ()):
        if not isinstance(entry,list) or len(entry)!=4:
            continue
        start, end, sheet, rect = entry
        digest = by_cue[i] if i<len(by_cue) else sheets.get(sheet)
        if digest and isinstance(rect,list) and len(rect)==4:
            result[i] = key('v',(scan['scene'],start,end,digest,tuple(rect)))
    return result

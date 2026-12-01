"""Measure other detected faces inside a candidate's final source-space crop."""
import json


def measure(crop, other_boxes):
    left, top, right, bottom = crop
    count, coverage = 0, 0.
    for x, y, width, height in other_boxes:
        overlap_width = min(right, x + width) - max(left, x)
        overlap_height = min(bottom, y + height) - max(top, y)
        if overlap_width > 0 and overlap_height > 0:
            coverage += (overlap_width / width) * (overlap_height / height)
            count += 1
    return {'other_faces_in_crop': count, 'face_isolation': 1 / (1 + coverage)}


def cue_measure(db, scan, cue, own_face, crop):
    # Rejected and unassigned observations still depict a face in the image.
    rows = db.execute('SELECT geometry FROM observations WHERE scan=? AND cue=? AND id IS NOT ?',
                      (scan, cue, own_face))
    return measure(crop, (json.loads(row[0])[:4] for row in rows))


def body_measure(db, row, person, crop):
    own = row['own_face']
    if own is None:
        # A face can have a known owner even when this pose has no detector link.
        matches = db.execute('SELECT o.id FROM observations o JOIN members m ON m.observation=o.id '
                             'WHERE o.scan=? AND o.cue=? AND m.person=? LIMIT 2',
                             (row['scan'], row['cue'], person)).fetchall()
        if len(matches) == 1:
            own = matches[0][0]
    return cue_measure(db, row['scan'], row['cue'], own, crop)


def source_bounds(crop, size, source):
    """Project a retained (possibly downscaled) crop back onto the VTT cue."""
    left, top, right, bottom = map(round, source)  # PIL rounds the source edges when cropping.
    sx, sy = (right - left) / size[0], (bottom - top) / size[1]
    return (left + crop[0] * sx, top + crop[1] * sy,
            left + crop[2] * sx, top + crop[3] * sy)

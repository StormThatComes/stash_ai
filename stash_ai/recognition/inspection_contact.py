"""Reconstruct the recorded contact head comparison on the original cue geometry."""
import math

from .contact_face_evidence import _points, head_pairs
from .models import checked_detection


def contact_geometry(proof, face_id, face_row, person):
    if not isinstance(proof, dict) or proof.get('face') != face_id:
        return None
    thresholds = proof.get('thresholds')
    if not isinstance(thresholds, dict):
        return None
    limit = thresholds.get('head_error')
    if type(limit) not in (int, float) or not 0 <= limit <= 1:
        return None
    try:
        face = checked_detection(face_row)
        pairs = [(index, tuple(point), target, error)
                 for index, point, target, error in head_pairs(face, _points(person))]
        # A recovered face can reuse an observation ID with different geometry.
        # Only draw distances consistent with the evidence in this observation.
        if (not pairs or not math.isclose(max(pair[3] for pair in pairs), proof['head_error'])
                or [i for i, _, _, e in pairs if e <= limit] != proof['head_points']):
            return None
    except (ValueError, KeyError, TypeError, IndexError, OverflowError):
        return None
    return dict(pairs=pairs, limit=limit, side=min(face.box[2:]))


def draw_contact(draw, contact, bounds, sx, sy):
    left, top = bounds[:2]
    side, limit = contact['side'], contact['limit']
    radius = side * limit
    labels = []
    for index, pose, landmark, error in contact['pairs']:
        x, y = (landmark[0]-left)*sx, (landmark[1]-top)*sy
        px, py = (pose[0]-left)*sx, (pose[1]-top)*sy
        passes = error <= limit
        color = (63, 209, 250) if passes else (255, 88, 68)
        draw.ellipse((x-radius*sx, y-radius*sy, x+radius*sx, y+radius*sy), outline=color)
        draw.line((x, y, px, py), fill=color, width=2)
        draw.ellipse((x-2, y-2, x+2, y+2), fill=(255, 220, 0))
        draw.rectangle((px-3, py-3, px+3, py+3), outline=color)
        name = ('nose', 'left eye', 'right eye')[index]
        labels.append(f"{name} {error*side:.2f} px ({'pass' if passes else 'over'})")
    return (f"Contact landmarks · face dots, pose squares · radius {radius:.2f} px "
            f"({limit:.4g} × shorter face side) · " + ', '.join(labels))

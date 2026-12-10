"""Reconstruct the recorded contact head comparison on the original cue geometry."""
import math

from .contact_face_evidence import VERSION
from .face_pose_points import head_pairs, pose_points
from .models import checked_detection


def contact_geometry(proof, face_id, face_row, person, *, body_id=None):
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
                 for index, point, target, error in head_pairs(face, pose_points(person, include_contested=proof.get('version') != VERSION))]
        # A recovered face can reuse an observation ID with different geometry.
        # Only draw distances consistent with the evidence in this observation.
        if (not pairs or not math.isclose(max(pair[3] for pair in pairs), proof['head_error'])
                or [i for i, _, _, e in pairs if e <= limit] != proof['head_points']):
            return None
    except (ValueError, KeyError, TypeError, IndexError, OverflowError):
        return None
    result = dict(pairs=pairs, limit=limit, side=min(face.box[2:]))
    upper = proof.get('upper_body', {})
    if upper.get('mask'):
        result['mask_body'] = body_id
        probes = upper.get('mask_probes')
        if probes and (probes.get('landmarks') == [] or probes.get('landmarks') == [list(p) for p in face.landmarks]):
            result['mask_probes'] = probes
    return result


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


def draw_mask_probes(draw, probes, bounds, sx, sy):
    left, top = bounds[:2]

    def project(point):
        return ((point[0]-left)*sx, (point[1]-top)*sy)

    worst = [project(p) for p in probes['worst_line']]
    draw.line(worst, fill=(255, 195, 50), width=3)
    if probes['longest_gap']:
        start, end = [project(p) for p in probes['longest_gap']]
        color = (245, 50, 180)
        draw.line((start, end), fill=color, width=3)
        for x, y in (start, end):
            draw.ellipse((x-2, y-2, x+2, y+2), fill=color)
    outside = []
    names = ('right eye', 'left eye', 'nose', 'mouth corner 1', 'mouth corner 2')
    for name, point, inside in zip(names, probes['landmarks'], probes['inside']):
        x, y = project(point)
        color = (70, 235, 235) if inside else (255, 75, 58)
        draw.ellipse((x-3, y-3, x+3, y+3), fill=color, outline=(0, 0, 0))
        if not inside:
            outside.append(name)
    worst_label = probes.get('worst_segment', 'lowest coverage')
    gap_label = probes.get('gap_segment', 'longest gap') if probes['longest_gap'] else 'no gap'
    membership = ('landmarks cyan inside / red outside · outside: '+(', '.join(outside) or 'none')
                  if probes['landmarks'] else 'face landmark membership unavailable')
    return f'Contact mask probes · {membership} · amber: {worst_label} · pink: {gap_label}'

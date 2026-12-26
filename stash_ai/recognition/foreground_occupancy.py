"""Measure unsupported face occupancy without retaining decoded masks in plans."""
import json
import zlib

from .mask_usage import uses
from .retained_body_masks import mask_pixels


def unsupported_heads(db, rows, regions, room):
    """Check only lone, partial silhouettes with an unexplained face detection."""
    if not regions or room <= 0:
        return {}
    from .body_identity import quality
    found = {}
    for row in rows:
        boxes = regions.get(row['cue'])
        if not boxes or row.get('face') or row.get('face_person') or len(boxes) > 16:
            continue
        if quality(row).get('detected_people') != 1:
            continue
        pose = json.loads(row['geometry'])
        ref = pose.get('pose_refinement') or {}
        indices = set(ref.get('support_indices', ()))
        if (not uses(pose, 'contact_confirmation') or not ref.get('mask_valid')
                or ref.get('bounds') != pose.get('bounds') or not pose.get('bounds')
                or not {5, 6} <= indices or indices & {0, 1, 2, 11, 12}):
            continue
        x, y, right, bottom = pose['bounds']
        width, height = right - x, bottom - y
        size = width * height
        if size <= 0 or size * 2 > room:
            continue
        packed = db.execute('SELECT mask FROM body_quality_masks WHERE observation=?',
                            (row['id'],)).fetchone()
        if not packed or not packed[0]:
            continue
        try:
            bits = mask_pixels(packed[0], width, height)
        except (ValueError, zlib.error):
            continue
        try:
            for l, t, r, b in boxes:
                x1, y1, x2, y2 = round(l) - x, round(t) - y, round(r) - x, round(b) - y
                if min(x2 - x1, y2 - y1) < 16 or x2 <= 0 or y2 <= 0:
                    continue
                count = int(bits[max(y1, 0):y2, max(x1, 0):x2].sum())
                fraction = count / ((x2 - x1) * (y2 - y1))
                if fraction >= .8:
                    found[row['id']] = max(found.get(row['id'], 0.), fraction)
        finally:
            del bits
    return found


def withhold(scene, occupied):
    """Withdraw only the suspect auxiliary, preserving anchors and face claims."""
    from .foreground_identity import change
    for oid, fraction in occupied.items():
        d = scene.decisions.get(oid, {})
        if (d.get('reason') == 'body_core_attachment' and d.get('role') == 'auxiliary'
                and d.get('status') == 'accepted' and d.get('person') not in scene.protected):
            change(d, None, 'mask_unexplained_head', status='withheld',
                   unexplained_face_fraction=fraction)

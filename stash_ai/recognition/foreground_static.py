"""Reconcile local, independently repeated masks in a fixed view."""
from itertools import combinations, product
import json

from .body_identity import independent, quality
from .foreground_motion import frame_distance
from .foreground_occupancy import _intersection, _measured_crop, _read_mask


def _overlap(db, group, room):
    """Require actual foreground overlap, not just matching crop coordinates."""
    masks = []
    minimum = 1.
    for row in group:
        pose = json.loads(row['geometry'])
        ref = pose.get('pose_refinement') or {}
        if not _measured_crop(pose, ref):
            return
        x, y, right, bottom = ref['bounds']
        room -= 2048 + 3 * (right-x) * (bottom-y)
        if room < 0:
            return
        current = _read_mask(db, (row, ref, None))
        if current is None:
            return
        for other, count in masks:
            shared = _intersection(current, other)
            minimum = min(minimum, shared / (count + ref['mask_pixels'] - shared))
            if minimum < .70:
                return
        masks.append((current, ref['mask_pixels']))
    return minimum


def _groups(scene, rows):
    for owner in sorted({r['person'] for r in rows if r['person']}):
        group = scene.groups[owner]
        if (not 2 <= len(group) <= 6 or len({r['scan'] for r in group}) != 1
                or any(r['proof'].get('reason') not in ('mask_group_confirmed', 'mask_torso_support',
                       'body_scene_core', 'body_core_attachment', 'contact_birth_pending',
                       'mask_global_confirmation') for r in group)):
            continue
        if all(quality(r).get('pixel_digest') and quality(r).get('frame_size') and scene.eligible(r)
               and scene.mask(r)['torso'] == 4 and scene.mask(r)['head'] >= 1
               and not quality(r).get('mask_overlap_peak') for r in group):
            yield group


def stationary(db, scene, first, second, room):
    for a, b in product(_groups(scene, first), _groups(scene, second)):
        group = a + b
        if not any(all(r['status'] == 'accepted' for r in side) for side in (a, b)):
            continue
        if (len(independent(group, scene.settings)) != len(group)
                or min(frame_distance(x, y) for x in a for y in b) > 16):
            continue
        values = []
        for x, y in combinations(group, 2):
            value = scene.score(x, y)
            if not (value >= max(.70, scene.floor + 2 * scene.margin)
                    and value - max(scene.rival(x, y), scene.rival(y, x)) >= 2 * scene.margin):
                break
            values.append(value)
        else:
            overlap = _overlap(db, group, room)
            if overlap is None:
                continue
            # Keep the frozen side. Otherwise prefer the stronger anchor bank.
            def order(rows):
                return (rows[0]['selected'], not all(r['status'] == 'accepted' for r in rows),
                        not any(r['proof'].get('global_merge') for r in rows),
                        -sum(r['role'] == 'anchor' for r in rows),
                        -len(rows), sorted(quality(r)['pixel_digest'] for r in rows))
            root = min((a, b), key=order)
            if any(r['status'] != 'accepted' for r in root):
                continue
            yield ('mask_stationary_return', [(root[0]['person'], group)],
                   dict(witness_ids=[r['id'] for r in group], minimum=min(values), mask_iou=overlap))

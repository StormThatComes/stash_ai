"""Negative evidence from two simultaneous, persistent body positions."""
import json

from .body_identity import independent, quality
from .foreground_identity import change
from .foreground_motion import frame_distance
from .rf_instances import iou


def _bounds(row):
    box = json.loads(row['geometry']).get('bounds')
    if box and len(box) == 4 and box[0] < box[2] and box[1] < box[3]:
        return box


def _occupant(scene, source, target, floor):
    # A withheld torso may disprove a swap. It cannot grant an identity.
    options = []
    for peer in scene.by_cue[target['cue']]:
        if (peer is target or not scene.mask(peer) or not (box := _bounds(peer))
                or iou(_bounds(source), box) < .7 or iou(_bounds(target), box) > 0):
            continue
        value = scene.score(source, peer)
        if value >= floor and len(independent([source, peer], scene.settings)) == 2:
            options.append((peer['id'], value))
    if len(options) == 1:
        return options[0]


def _unreliable_jump(scene, a, b):
    """A competing match disproves uniqueness, never establishes an owner."""
    for r in (a, b):
        m = scene.mask(r)
        if (len(scene.by_cue[r['cue']]) < 3 or quality(r).get('source_gap') is not False
                or not m['frame'] or m['pixels'] >= .10 * m['frame'][0] * m['frame'][1]):
            return
    left, right = sorted((_bounds(a), _bounds(b)))
    if right[0] - left[2] < max(left[2] - left[0], right[2] - right[0]):
        return
    score = scene.score(a, b)
    for x, y in ((a, b), (b, a)):
        for peer in scene.by_cue[y['cue']]:
            if (peer is y or not scene.mask(peer) or not _bounds(peer) or iou(_bounds(peer), _bounds(y))
                    or len(independent([x, peer], scene.settings)) != 2):
                continue
            value = scene.score(x, peer)
            if value >= max(scene.floor + .10, score + scene.margin):
                return dict(witness_ids=[x['id'], y['id'], peer['id']], score=score, rival=value)


def veto(scene):
    """Withdraw the unsupported core as a unit. Never retain a synthetic majority."""
    for owner, group in scene.groups.items():
        if (owner in scene.protected or not 2 <= len(group) <= scene.window or
                any(not scene.unclaimed(r) or r.get('_face_vector') is not None
                    or scene.decisions[r['id']].get('reason') != 'body_scene_core'
                    or scene.decisions[r['id']].get('role') != 'anchor'
                    or scene.decisions[r['id']].get('status') != 'accepted'
                    or not scene.mask(r) for r in group)):
            continue
        ordered = sorted(group, key=lambda r: r['cue'])
        for a, b in zip(ordered, ordered[1:]):
            if (b['cue'] != a['cue'] + 1 or not 0 < b['seconds'] - a['seconds'] <= 3
                    or max(len(scene.by_cue[r['cue']]) for r in (a, b)) > 16
                    or quality(a).get('view_shot') is None or quality(a)['view_shot'] != quality(b).get('view_shot')
                    or frame_distance(a, b) > 10 or not _bounds(a) or not _bounds(b) or iou(_bounds(a), _bounds(b))):
                continue
            floor = max(.7, scene.floor, scene.score(a, b) + max(.15, 2 * scene.margin))
            left = _occupant(scene, a, b, floor)
            right = _occupant(scene, b, a, floor) if left else None
            if left and right:
                proof = dict(witness_ids=[a['id'], left[0], b['id'], right[0]], minimum=min(left[1], right[1]))
                reason = 'conflicting_body_positions'
            elif len(group) == 2 and (proof := _unreliable_jump(scene, a, b)):
                reason = 'ambiguous_background_motion'
            else:
                continue
            for r in group:
                change(scene.decisions[r['id']], None, reason, status='withheld', mask_positions=proof)
            break

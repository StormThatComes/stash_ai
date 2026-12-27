"""Contain weak and contested births after local confirmation has finished."""
import json
from collections import Counter

from .body_identity import quality
from .contact_face_evidence import retained
from .foreground_identity import change


def defer(scene):
    counts = Counter(d['person'] for d in scene.decisions.values() if d.get('person'))
    if scene.settings['min_support'] < 2:
        return
    for cue, rows in scene.by_cue.items():
        for row in rows:
            d = scene.decisions[row['id']]
            owner = d.get('person')
            if (not owner or owner in scene.protected or counts[owner] != 1
                    or d.get('status') != 'provisional' or not scene.unclaimed(row)
                    or d.get('reason') not in ('body_scene_core', 'contact_birth_pending')
                    or not scene.mask(row) or row.get('face_anchor')):
                continue
            q = quality(row)
            link = retained(row, q)
            signals = (q.get('contact_review') or {}).get('signals', ())
            cropped = ('incomplete_close_view' in signals and q.get('border_edges')
                       and link.get('reason') == 'mask_upper_body_gap')
            blocked = (d.get('track_blocker') or {}).get('reason') == 'unresolved_partner'
            # The face was unavailable or observed just once across a gap.
            # Do not let an anonymous singleton compete with a supported turn.
            disrupted = (blocked and (q.get('box_overlap') or 0.) > 0
                         and (q.get('source_gap') or (row.get('face_rejected') and d['role'] == 'anchor'))
                         and any(scene.decisions[peer['id']].get('status') == 'accepted'
                                 and counts[scene.decisions[peer['id']]['person']] > 1 for peer in rows))
            if cropped or disrupted:
                change(d, None, 'unresolved_mask_singleton', status='withheld',
                       mask_pending=dict(upper_body_gap=bool(cropped), disputed_partner=bool(disrupted),
                                         source_gap=bool(q.get('source_gap'))))


def _stronger(scene, query, target):
    """Only compare simultaneous candidates. Their positions across images are irrelevant."""
    from .body_identity import independent
    from .crowd_context import pair
    from .foreground_positions import _bounds
    from .rf_instances import iou

    box = _bounds(target)
    if not box:
        return None

    value = scene.score(query, target)
    best = None
    for other in scene.by_cue[target['cue']]:
        if other is target or not scene.mask(other) or not (adjacent := _bounds(other)):
            continue
        if iou(box, adjacent):
            people = [json.loads(row['geometry']) for row in (target, other)]
            if (box == adjacent or any(len(p.get('keypoints') or ()) < 13 or
                    (p.get('keypoint_visibility') is not None and len(p['keypoint_visibility']) < 13)
                    for p in people) or not pair(people)):
                continue
        score = scene.score(query, other)
        if (score >= max(scene.floor, value + scene.margin)
                and len(independent([query, other], scene.settings)) == 2):
            best = max(best or (), (score, other['id']))
    if best:
        return value, best[0], best[1]


def contest(scene):
    """A pending row must lose every independent comparison before it is withheld."""
    from .body_identity import independent

    changes = []
    for owner, group in scene.groups.items():
        if (owner in scene.protected or not 2 <= len(group) <= scene.window
                or any(not scene.unclaimed(r) or r.get('face_anchor') or r.get('_face_vector') is not None
                       or (d := scene.decisions[r['id']]).get('person') != owner
                       or d.get('status') != 'provisional' or d.get('reason') != 'contact_birth_pending'
                       for r in group)
                or len(independent(group, scene.settings)) != len(group)):
            continue
        for query in group:
            if not scene.mask(query):
                continue
            comparisons = []
            for target in group:
                if target is query:
                    continue
                match = _stronger(scene, query, target)
                if not match:
                    break
                score, rival, oid = match
                comparisons.append((target['id'], oid, score, rival))
            else:
                comparisons.sort()
                changes.append((query, dict(
                    witness_ids=[oid for left, right, _, _ in comparisons for oid in (left, right)],
                    scores=[v for _, _, v, _ in comparisons], rivals=[v for _, _, _, v in comparisons],
                    margin=min(rival-score for _, _, score, rival in comparisons))))
    for row, proof in changes:
        change(scene.decisions[row['id']], None, 'pending_body_competition', status='withheld',
               mask_competition=proof)

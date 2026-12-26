"""Limit appearance-only decisions when the visible people match one another."""
from itertools import combinations
import json
import uuid

from .body_identity import quality
from .body_origins import physical_key
from .foreground_identity import accept, change
from .track_geometry import torso_points


def crowded(scene):
    """Require repeated, scene-wide collisions. A single shared outfit is insufficient."""
    groups = scene.by_cue
    if (scene.protected or scene.reserved or not 2 <= len(groups) <= scene.window
            or any(not 2 <= len(group) <= 12 for group in groups.values())
            or any(r.get('face_person') or r.get('face_anchor')
                   for group in groups.values() for r in group)):
        return
    dense = []
    collisions = []
    for cue, group in groups.items():
        edges = 0
        rivals = set()
        for a, b in combinations(group, 2):
            value = scene.score(a, b)
            if value >= scene.settings['cohesion_threshold']:
                rivals.update((a['id'], b['id']))
            edges += value >= scene.floor
        if len(rivals) != len(group):
            return  # do not discard an appearance that stands out
        n = len(group)
        if n >= 3 and 2 * edges >= n:
            collisions.append(cue)
        if n >= 3 and 3 * edges >= n * (n - 1):
            dense.append(cue)
    if len(dense) >= max(2, scene.settings['min_support']) and len(dense) * 2 >= len(groups):
        return sorted(dense)
    # A missing crop can break the clique density test even when every
    # visible person still has a simultaneous rival. Only use the fallback
    # if this recurs in *every* frame. The complete-frame gate below still
    # has to prove an actual layout before any new person can be accepted.
    if len(collisions) == len(groups) and len(collisions) >= scene.settings['min_support']:
        return sorted(collisions)


def clear(row, scene):
    """A distinct subject needs a complete, uncontested torso in the source frame."""
    q = quality(row)
    pose = json.loads(row['geometry'])
    bounds = pose.get('bounds')
    if (not scene.unclaimed(row) or not bounds or len(bounds) != 4
            or not q.get('pixel_digest') or not q.get('frame_size')
            or q.get('keypoints', 0) < scene.settings.get('anchor_min_keypoints', 0)
            or q.get('border_edges') != 0 or q.get('keypoints', 0) < 10
            or (q.get('box_overlap') or 0.) > .1 or q.get('mask_overlap_peak')
            or q.get('collection_failures') or q.get('query_only')
            or (q.get('contact_review') or {}).get('signals')
            or len(torso_points(pose)) != 4
            or scene.decisions[row['id']].get('reason') in ('mask_unexplained_head', 'mask_multiple_foregrounds')):
        return False
    if pose.get('pose_refinement') is not None or q.get('contact_review'):
        mask = scene.mask(row)
        if not mask or mask['torso'] != 4 or mask['head'] < 2:
            return False
    x, y, right, bottom = bounds
    return (0 < right - x < bottom - y and
            all(x <= u <= right and y <= v <= bottom for u, v in torso_points(pose).values()))


def distinct(group):
    """Recheck containment even if the overlap telemetry was unavailable."""
    boxes = [json.loads(r['geometry'])['bounds'] for r in group]
    for (x, y, r, b), (u, v, s, t) in combinations(boxes, 2):
        overlap = max(0, min(r, s) - max(x, u)) * max(0, min(b, t) - max(y, v))
        if overlap > .1 * min((r - x) * (b - y), (s - u) * (t - v)):
            return False
    return True


def frames(scene, dense):
    for cue in dense:
        rows = scene.by_cue[cue]
        if (all(quality(r).get('detected_people') == len(rows) and clear(r, scene) for r in rows)
                and len({quality(r)['pixel_digest'] for r in rows}) == len(rows)
                and distinct(rows)):
            yield rows


def resolve(scene, record):
    """Separate an observed subject count from evidence for re-identification.

    One mutually exclusive, complete frame can establish scene-local people.
    Their clothing is not an identity reference. Leaving uncertain views
    unassigned prevents them from joining two people through another scene.
    """
    if not all(k in record for k in ('scope', 'namespace', 'scene', 'input_sha')):
        return False
    dense = crowded(scene)
    if not dense:
        return False
    candidates = list(frames(scene, dense))
    chosen = max(candidates, key=lambda group: (len(group), sum(quality(r).get('height', 0) for r in group),
                                               -group[0]['cue']), default=[])
    proof = dict(collision_cues=len(dense), subjects=len(chosen), threshold=scene.floor,
                 witness_ids=sorted(r['id'] for r in chosen))
    selected = {}
    for row in chosen:
        owner = str(uuid.uuid5(uuid.NAMESPACE_URL, 'visible-body/' + physical_key(record, row)))
        selected[row['id']] = owner
    from .foreground_motion import distinctive, neighbours
    links = {}
    if chosen:
        sources = {chosen[0]['cue']: chosen}
        roots = {r['id']: r for r in chosen}
        for a, b, metrics in neighbours(scene, chosen, candidates):
            links[b['id']] = (a, 'cohort_motion', dict(metrics, adjacent=a['id']))
            sources[b['cue']] = scene.by_cue[b['cue']]
            roots[b['id']] = a
        for group in scene.by_cue.values():
            if group is chosen or any(r['id'] in links for r in group):
                continue
            # Only direct physical matches may corroborate a return. Reject
            # competing proposals in either direction, including across views.
            proposals = {}
            for source in sources.values():
                for a, b, metrics in distinctive(scene, source, group):
                    root = roots[a['id']]
                    key = (root['id'], b['id'])
                    proposals.setdefault(key, (root, 'cohort_reappearance', dict(metrics, adjacent=a['id'])))
            for (owner, oid), match in proposals.items():
                if sum(x == owner or y == oid for x, y in proposals) == 1:
                    links[oid] = match
    for group in scene.by_cue.values():
        for row in group:
            d = scene.decisions[row['id']]
            if row['id'] in selected:
                accept(d, selected[row['id']], 'distinct_visible_subject', mask_cohort=proof)
            elif row['id'] in links:
                source, reason, metrics = links[row['id']]
                accept(d, selected[source['id']], reason,
                       mask_cohort=dict(proof, **metrics))
            elif d.get('person'):
                change(d, None, 'indistinguishable_bodies', status='withheld', mask_cohort=proof)
    return True

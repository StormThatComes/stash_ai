"""Limit appearance-only decisions when the visible people match one another."""
from itertools import combinations
import json
import uuid

from .body_identity import quality
from .body_origins import physical_key
from .body_numeric import domain
from .face_pose_points import pose_points
from .foreground_identity import accept, change
from .track_geometry import torso_points


def independent_views(groups, cues):
    """Reuse of a crop or exposure cannot confirm a second collision."""
    pixels, times = set(), set()
    for cue in sorted(cues):
        rows = groups[cue]
        keys = {quality(row).get('pixel_digest') for row in rows}
        time = rows[0].get('seconds')
        if (len(keys) != len(rows) or not all(keys) or pixels & keys
                or time is None or time in times or any(r.get('seconds') != time for r in rows)):
            continue
        pixels.update(keys)
        times.add(time)
        yield cue


def two_rivals(scene, row, group):
    peers = [r for r in group if quality(r).get('pixel_digest') and scene.score(row, r) >= scene.floor
             and len(json.loads(r['geometry']).get('bounds') or ()) == 4]
    return any(quality(a)['pixel_digest'] != quality(b)['pixel_digest'] and distinct([a, b])
               for a, b in combinations(peers, 2))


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
    raw_dense = []
    penalty = getattr(scene.scores, 'mask_penalty', 0.)
    isolated = []
    incomplete = set()
    for cue, group in groups.items():
        edges = raw_edges = 0
        rivals = set()
        for a, b in combinations(group, 2):
            value = scene.score(a, b)
            if value >= scene.settings['cohesion_threshold']:
                rivals.update((a['id'], b['id']))
            edges += value >= scene.floor
            if penalty:
                # The penalty reduces positive evidence across crop domains.
                # It does not show that simultaneous people look different.
                raw = value
                x, y = domain(a), domain(b)
                if x is not None and y is not None and x != y:
                    raw = scene.scores.face_similarity(a['_vector'], b['_vector'])
                raw_edges += raw >= scene.floor
        n = len(group)
        if penalty:
            if n >= 3 and edges and 3 * raw_edges >= n * (n - 1):
                raw_dense.append(cue)
        if len(rivals) != n:
            isolated.extend(row for row in group if row['id'] not in rivals)
        elif n >= 3:
            if 2 * edges >= n:
                collisions.append(cue)
            if 3 * edges >= n * (n - 1):
                dense.append(cue)
        counts = [quality(row).get('detected_people') for row in group]
        if all(type(count) is int and count > n for count in counts):
            incomplete.add(cue)
    required = max(2, scene.settings['min_support'])
    if not isolated:
        if len(dense) >= required and len(dense) * 2 >= len(groups):
            return sorted(dense), False, False
        if len(collisions) == len(groups) and len(collisions) >= required:
            return sorted(collisions), False, False

    # A rejected crop can turn a five-person frame into a pair and dilute
    # the density check. Incomplete frames may block an appearance-only
    # birth, never provide the layout for a new identity on this path.
    if penalty and incomplete and not isolated and len(raw_dense) >= required:
        independent = list(independent_views(groups, raw_dense))
        if (len(independent) >= required and len(independent) * 2 >= len(groups.keys() - incomplete)
                and any(cue not in dense for cue in independent)):
            return independent, True, True
    dense = list(independent_views(groups, dense))
    if (not incomplete or len(dense) < required
            or len(dense) * 2 < len(groups.keys() - incomplete)):
        return
    for row in isolated:
        # Keep a distinguishable participant, even a singleton. A lost
        # rival only explains this isolation if the same crop matches two
        # mutually exclusive bodies in another, dense frame.
        if row['cue'] not in incomplete or not any(
                two_rivals(scene, row, groups[cue])
                for cue in dense):
            return
    return sorted(dense), True, False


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


def measured(row, scene):
    pose = json.loads(row['geometry'])
    support = (pose.get('pose_refinement') or {}).get('support_indices')
    if not support or not scene.mask(row):
        return False
    points = set(support).intersection(pose_points(pose))
    points.difference_update((quality(row).get('contact_review') or {}).get('peer_only_joints', ()))
    return {5, 6, 11, 12} <= points and len(points.intersection(range(5))) >= 2


def partial_layout(scene, dense):
    """Two consistent subsets can corroborate visibility, never a cross-view ID."""
    from .foreground_motion import neighbours

    if max(scene.settings['min_support'], scene.settings.get('contact_birth_support', 2)) > 2:
        return
    layouts = []
    for cue in dense:
        if cue + 1 not in dense:
            continue
        left, right = scene.by_cue[cue], scene.by_cue[cue + 1]
        if len(left) != len(right):
            continue
        count = quality(left[0]).get('detected_people')
        if type(count) is not int or not 0 < count - len(left) <= scene.settings.get('contact_max_hidden', 0):
            continue
        a, b = left[0]['seconds'], right[0]['seconds']
        if not 0 < b - a <= 3:
            continue
        shot = quality(left[0]).get('view_shot')
        size = quality(left[0]).get('frame_size')
        if shot is None or not all(quality(r).get('transition_verified') is True for r in right):
            continue
        if not all(r['seconds'] == t and quality(r).get('detected_people') == count
                   and quality(r).get('view_shot') == shot and quality(r).get('frame_size') == size
                   and clear(r, scene) and measured(r, scene) for group, t in ((left, a), (right, b)) for r in group):
            continue
        if (len({quality(r)['pixel_digest'] for r in left + right}) != 2 * len(left)
                or not distinct(left) or not distinct(right)):
            continue
        if len(list(neighbours(scene, left, [right]))) == len(left):
            layouts.append((left, right, count))
    return max(layouts, default=None, key=lambda pair: (
        len(pair[0]), sum(quality(r).get('height', 0) for r in pair[0]), -pair[0][0]['cue']))


def resolve(scene, record):
    """Separate an observed subject count from evidence for re-identification.

    One mutually exclusive, complete frame can establish scene-local people.
    Their clothing is not an identity reference. Leaving uncertain views
    unassigned prevents them from joining two people through another scene.
    """
    if not all(k in record for k in ('scope', 'namespace', 'scene', 'input_sha')):
        return False
    collision = crowded(scene)
    if not collision:
        return False
    dense, incomplete, raw_veto = collision
    candidates = [] if incomplete else list(frames(scene, dense))
    chosen = max(candidates, key=lambda group: (len(group), sum(quality(r).get('height', 0) for r in group),
                                               -group[0]['cue']), default=[])
    subset = partial_layout(scene, dense) if not chosen and not incomplete else None
    if subset:
        chosen, corroborating, count = subset
    proof = dict(collision_cues=len(dense), subjects=len(chosen), threshold=scene.floor,
                 witness_ids=sorted(r['id'] for r in chosen))
    if incomplete:
        proof['incomplete_views'] = True
    if raw_veto:
        proof['raw_collision_veto'] = True
    if subset:
        proof.update(incomplete_views=True, detected_people=count,
                     corroborating_ids=sorted(r['id'] for r in corroborating))
    selected = {}
    for row in chosen:
        owner = str(uuid.uuid5(uuid.NAMESPACE_URL, 'visible-body/' + physical_key(record, row)))
        selected[row['id']] = owner
    from .foreground_motion import distinctive, neighbours
    links = {}
    if chosen and not subset:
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
                reason = 'partial_visible_subject' if subset else 'distinct_visible_subject'
                accept(d, selected[row['id']], reason, mask_cohort=proof)
            elif row['id'] in links:
                source, reason, metrics = links[row['id']]
                accept(d, selected[source['id']], reason,
                       mask_cohort=dict(proof, **metrics))
            elif d.get('person'):
                change(d, None, 'indistinguishable_bodies', status='withheld', mask_cohort=proof)
    return True

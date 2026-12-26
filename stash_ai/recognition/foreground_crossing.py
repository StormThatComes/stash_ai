"""Resolve a provisional swap using uninterrupted torso motion and a second head.

Face regions provide occupancy constraints only. Rejected faces never enter
the comparison bank. A partial pose can veto a swap without becoming a vote.
"""
import json
import math
from collections import Counter

from .body_identity import independent, quality
from .foreground_clock import step
from .foreground_identity import accept
from .mask_usage import uses


def torso(row):
    g = json.loads(row['geometry'])
    ref = g.get('pose_refinement') or {}
    q = quality(row)
    review = q.get('contact_review') or {}
    stages = review.get('stages') or {}
    if (not uses(g, 'contact_confirmation') or row.get('rejected') or q.get('query_only') or q.get('collection_failures')
            or q.get('mask_overlap_peak') != 0 or not stages.get('validated') or not stages.get('final_mask')
            or review.get('signals') or review.get('peer_head_hits') or review.get('risk') == 'corroborated'
            or (review.get('peers') or {}).get('max_peer_core_hits', 0) >= 2
            or not ref.get('mask_valid') or ref.get('mask_conflict') or not ref.get('mask_pixels')
            or ref.get('bounds') != g.get('bounds') or not q.get('frame_size')):
        return
    w, h = q['frame_size']
    if ref['mask_pixels'] < .05 * w * h:
        return
    points = g.get('keypoints') or []
    ids = set(ref.get('support_indices', ())) - set(review.get('peer_only_joints', ()))
    core = sorted(ids & {5, 6, 11, 12})
    if not ids & {5, 6} or not ids & {11, 12} or max(core) >= len(points):
        return
    center = tuple(sum(points[i][axis] for i in core) / len(core) for axis in (0, 1))
    return center, math.sqrt(ref['mask_pixels'])


def other_head(regions, cue, control, current):
    """Require one distinct head near the partner and away from the torso path."""
    center, scale = control
    position, _ = current
    candidates = []
    for l, t, r, b in regions.get(cue, ()):
        head = (l + r) / 2, (t + b) / 2
        if (.18 * scale <= max(r - l, b - t) <= .6 * scale
                and math.dist(center, head) <= .75 * scale
                and math.dist(position, head) > scale):
            candidates.append(head)
    if len(candidates) == 1:
        return candidates[0]


def proposal(scene, start, end, regions, *, boundary=None, veto_only=False):
    """Find a unique continuous alternate path through a short occlusion."""
    settings = scene.settings
    a, b = start['cue'], end['cue']
    window = range(a if veto_only else a - 1, b + 1)
    if ((a == 0) != veto_only or b - a < 2 or b - a > min(settings['contact_max_hidden'], 4)
            or len(window) > scene.window or any(not 1 <= len(scene.by_cue.get(i, ())) <= 16 for i in window)
            or not start.get('linked_geometry') or end.get('face')
            or any(not scene.eligible(r) or scene.mask(r)['head'] < 3 or scene.mask(r)['torso'] < 3
                   for r in (start, end)) or not scene.mask(start)['separated']):
        return
    control = torso(start)
    last = torso(end)
    shot = scene.mask(start)['shot']
    if not control or not last or shot is None or scene.mask(end)['shot'] != shot:
        return
    path = []
    for cue in window:
        choices = [(r, t) for r in scene.by_cue[cue] if r is not start and (t := torso(r))]
        if len(choices) != 1:
            return
        r, t = choices[0]
        if (not scene.unclaimed(r) or r.get('_face_vector') is not None or quality(r).get('view_shot') != shot
                or quality(r).get('frame_size') != scene.mask(start)['frame']):
            return
        if path:
            prev, (pos, scale) = path[-1]
            crosses = prev['scan'] != r['scan']
            verified = boundary(prev, r) if crosses and boundary else (
                not crosses and quality(r).get('transition_verified'))
            if (not verified or quality(r).get('source_gap')
                    or not step(prev, r, 3)
                    or math.dist(pos, t[0]) > .7 * min(scale, t[1]) or not .7 <= t[1] / scale <= 1.4):
                return
        path.append((r, t))
    rows = [r for r, _ in path]
    first = None if veto_only else rows[0]
    mid = rows[:-1] if veto_only else rows[1:-1]
    owner = None
    if first is not None:
        d = scene.decisions[first['id']]
        owner = d.get('person')
        if (not owner or owner in scene.protected or len(scene.groups[owner]) != 1
                or d['status'] != 'provisional' or d.get('reason') != 'contact_birth_pending'
                or not scene.eligible(first) or scene.mask(first)['head'] < 3
                or any((cue, owner) in scene.reserved for cue in window)):
            return
    if (rows[-1] is not end or not scene.eligible(mid[0]) or not scene.mask(mid[0])['separated']
            or math.dist(torso(mid[0])[0], control[0]) < 1.25 * control[1]
            or len(independent(rows, settings)) != len(rows)):
        return
    for r in mid:
        m = scene.decisions[r['id']]
        ref = json.loads(r['geometry'])['pose_refinement']
        if (m['status'] != 'withheld' or m.get('reason') != 'body_anchor_keypoint_rules'
                or (ref.get('foreign_prompt_hits') or 0) > 1 or (ref.get('mask_score') or 0.) < .75):
            return
    heads = [other_head(regions, r['cue'], control, t) for r, t in path if r is not mid[0]]
    if any(h is None for h in heads) or any(math.dist(h, heads[0]) > .4 * control[1] for h in heads):
        return
    links = [scene.score(left, right) for left, right in zip(mid, mid[1:])]
    support = [scene.score(r, end) for r in mid]
    # Two independent positive matches and a stronger adjacent torso link
    # are necessary before replacing a high-scoring two-member hypothesis.
    if (min(support) < scene.floor + scene.margin or min(links) < scene.floor + 2 * scene.margin
            or min(links) < scene.score(start, mid[1]) + 2 * scene.margin
            or min(links) + scene.margin < scene.score(start, end)
            or (first is not None and scene.score(first, end) < settings['cohesion_threshold'] / 2)):
        return
    proof = dict(links=links, support=support, other_head_cues=len(heads),
                 witness_ids=[r['id'] for r in rows], competitor=start['id'])
    return owner, rows, proof


def separate(scene, regions):
    settings = scene.settings
    if (not regions or settings['min_support'] > 2 or settings['contact_birth_support'] > 2
            or settings['contact_max_people'] < 2 or not settings.get('scene_match_bonus')):
        return
    proposals = []
    for key, group in scene.groups.items():
        if (len(group) != 2 or key in scene.protected
                or any(scene.decisions[r['id']].get('status') != 'provisional'
                       or scene.decisions[r['id']].get('reason') != 'contact_birth_pending' for r in group)):
            continue
        start, end = sorted(group, key=lambda r: r['cue'])
        if (start['cue'], key) in scene.reserved:
            continue
        if start['cue'] == 0:
            # There is no independent earlier owner. A separated trajectory
            # can still veto the disputed endpoint, but cannot create an ID.
            result = proposal(scene, start, end, regions, veto_only=True)
            if result:
                from .foreground_identity import change
                change(scene.decisions[end['id']], None, 'mask_disputed_endpoint', status='withheld',
                       mask_path=result[2])
            continue
        result = proposal(scene, start, end, regions)
        if result:
            proposals.append((key, start, *result))
    seen = Counter(r['id'] for _, start, _, rows, _ in proposals for r in [start, *rows])
    for key, start, owner, rows, proof in proposals:
        if any(seen[r['id']] != 1 for r in [start, *rows]):
            continue
        for r in rows:
            # Partial masks are motion evidence only if a foreign prompt hit.
            if scene.mask(r):
                accept(scene.decisions[r['id']], owner, 'mask_occlusion_path', mask_path=proof)
        accept(scene.decisions[start['id']], key, 'mask_separate_subject', mask_path=proof)

"""Two simultaneous assignment checks corroborated by a separate local group."""
from collections import Counter, defaultdict
from itertools import combinations
import json

from .body_identity import independent, quality
from .contact_face_evidence import retained
from .foreground_identity import accept
from .foreground_pairs import dominant


def pairing(scene, cue):
    pair = dominant(scene.by_cue.get(cue, ()))
    if not pair:
        return
    for row in pair:
        if (not scene.eligible(row, allow_unbound=True) or quality(row).get('mask_overlap_peak') != 0
                or (json.loads(row['geometry'])['pose_refinement'].get('mask_score') or 0.) < .85):
            return
    for left, other in (pair, pair[::-1]):
        d, p = (scene.decisions[r['id']] for r in (left, other))
        if (d.get('reason') == 'contact_birth_pending' and d['status'] == 'provisional'
                and d.get('person') and d['person'] not in scene.protected
                and len(scene.groups[d['person']]) == 1 and scene.mask(left)['head'] >= 3
                and p.get('reason') == 'body_anchor_keypoint_rules' and p['status'] == 'withheld'
                and not p.get('person') and other.get('_face_vector') is None and scene.mask(other)['separated']):
            return left, other


def _plans(scene, *, split=False):
    cfg = scene.settings
    if (cfg['contact_max_people'] < 2 or cfg['min_support'] > 2 or cfg['contact_birth_support'] > 2
            or not cfg.get('track_similarity_threshold') or not cfg.get('scene_match_bonus')):
        return
    candidates = {}
    supports = defaultdict(list)
    for key, group in scene.groups.items():
        if key in scene.protected or len(group) != 2:
            continue
        if all(scene.decisions[r['id']].get('reason') == 'contact_birth_pending'
               and scene.decisions[r['id']]['status'] == 'provisional' for r in group):
            supports[min(r['cue'] for r in group)].append((key, group))
    if split:
        # A cut can leave one provisional core on each side. Require a stronger
        # direct match before treating two singletons as the supporting pair.
        single = []
        for key, group in scene.groups.items():
            if key in scene.protected or len(group) != 1:
                continue
            r = group[0]
            d = scene.decisions[r['id']]
            if (d.get('status') == 'provisional' and d.get('reason') in ('body_scene_core', 'contact_birth_pending')
                    and scene.eligible(r) and scene.mask(r)['head'] >= 3 and scene.mask(r)['torso'] >= 3):
                single.append(r)
        for a,b in combinations(sorted(single, key=lambda r:r['cue']), 2):
            if a['scan'] == b['scan'] or a['cue'] + 1 != b['cue']:
                continue
            if scene.score(a, b) >= scene.floor + max(.1, 2 * scene.margin):
                supports[a['cue']].append((a['person'], [a, b]))
    if not supports:
        return
    for cue, rows in scene.by_cue.items():
        if not any(scene.decisions[r['id']].get('reason') == 'contact_birth_pending' for r in rows):
            continue
        pair = pairing(scene, cue)
        if pair:
            candidates[cue] = pair
    for cue, (a, x) in candidates.items():
        if cue + 1 not in candidates:
            continue
        b, y = candidates[cue + 1]
        if (not 0 < b['seconds'] - a['seconds'] <= 5 or len(independent([a, b], cfg)) != 2
                or not any(retained(r, quality(r)).get('confirmed') for r in (a, b))
                or not scene.guard.allows(a, [b]) or not scene.guard.allows(b, [a])):
            continue
        threshold = max(cfg['cohesion_threshold'], cfg['track_similarity_threshold'],
                        cfg['match_threshold'] - min(cfg['ambiguity_margin'], .01))
        direct, companion = scene.score(a, b), scene.score(x, y)
        if (direct < threshold or companion < scene.floor + scene.margin
                or direct - max(scene.rival(a, b), scene.rival(b, a)) < 2 * scene.margin
                or companion - max(scene.rival(x, y), scene.rival(y, x)) < 2 * scene.margin):
            continue
        target = scene.decisions[a['id']]['person']
        if any((c, target) in scene.reserved for c in (cue, cue + 1)):
            continue
        distance = min(32, scene.window)
        local = (part for i in range(cue - distance + 1, cue + distance) for part in supports.get(i, ()))
        for owner, group in local:
            rows = sorted(group, key=lambda r: r['cue']) + [x, y]
            cues = {r['cue'] for r in rows}
            if (len(cues) != 4 or max(cues) - min(cues) >= scene.window
                    or any(len(scene.by_cue[c]) > 16 or (c, owner) in scene.reserved for c in cues)
                    or not all(scene.eligible(r) and scene.mask(r)['torso'] >= 3 for r in group)
                    or len(independent(rows, cfg)) != 4):
                continue
            links = []
            for p, q in combinations(rows, 2):
                score = scene.score(p, q)
                if (score < cfg['cohesion_threshold']
                        or score - max(scene.rival(p, q), scene.rival(q, p)) < scene.margin):
                    break
                links.append(score)
            else:
                if sum(links) / len(links) >= scene.floor + scene.margin:
                    proof = dict(direct=direct, threshold=threshold, minimum=min(links),
                                 witness_ids=[r['id'] for r in [a, b, *rows]])
                    yield target, owner, [a, b], rows, proof


def across(scene):
    """Offer the same six-witness test to the conflict-checked fragment plan."""
    pending = sum(d.get('status') == 'provisional' and d.get('reason') == 'contact_birth_pending'
                  for d in scene.decisions.values())
    if pending < 3 or not 4 <= len(scene.by_cue) <= 8:
        return
    for target, owner, pair, rows, proof in _plans(scene, split=True):
        scans = {r['scan'] for r in pair + rows}
        if (len(scans) not in (2, 3) or target == owner or
                not all(r['selected'] for r in pair + rows)
                or len({r['scan'] for r in rows}) < 2):
            continue
        yield 'mask_assignment_return', [(target, pair), (owner, rows)], dict(proof, scans=len(scans))


def assignment(scene):
    proposals = list(_plans(scene))
    used = Counter(oid for *_, proof in proposals for oid in proof['witness_ids'])
    for target, owner, pair, rows, proof in proposals:
        if all(used[oid] == 1 for oid in proof['witness_ids']):
            for r in pair:
                accept(scene.decisions[r['id']], target, 'mask_pair_assignment', mask_assignment=proof)
            for r in rows:
                accept(scene.decisions[r['id']], owner, 'mask_supported_companion', mask_assignment=proof)


def nominate(db, scans, rows, config, limits, room, *, body_only=None):
    """Retained scope may replay one unambiguous cut. Do not copy any labels."""
    from .body_guards import FaceGuard
    from .body_identity import Scores
    from .body_observations import contract
    from .foreground_fragments import pair, proposal, short_turns
    from itertools import chain
    from .foreground_pair_control import plans as controlled
    from .foreground_pixel_cut import matches as pixels
    from .foreground_occluded import cut_plans
    from .masked_face_claims import reservations

    groups = defaultdict(list)
    for r in rows:
        groups[r['scan']].append(r)
    if not 2 <= len(groups) <= 8:
        return
    from .foreground_repetition import prior_view
    ordinary = any(r['selected'] and r['status'] in ('provisional', 'withheld') for r in rows)
    if not ordinary and not (any(r['selected'] and prior_view(r) for r in rows)
                             and any(not r['selected'] and r['status'] == 'provisional' for r in rows)):
        return
    fragments = [(s, [dict(r, selected=True, clock_origin=s.get('clock_origin')) for r in groups[s['id']]],
                  reservations(db, s['id'], contract(config))) for s in scans if groups.get(s['id'])]
    scores = Scores(config)
    guard = FaceGuard(db, config, scores=scores)
    chosen = {s['id'] for s in scans if s['selected']}
    def plans():
        from .foreground_repetition import plans as repeated
        from .foreground_body_pair import plans as bodies
        # This is a read-only simulation of a joint rebuild. The scan flag
        # and the witness flags must agree, including for the dormant side.
        replay = [(dict(scan, selected=True), group, claims) for scan, group, claims in fragments]
        if not ordinary:
            # A fully accepted side can only nominate an extension of its
            # original group. It cannot reopen the face partition.
            yield from repeated(db, replay, limits, scores, guard, room)
            return
        yield from bodies(db, replay, limits, scores, guard, room)
        yield from repeated(db, replay, limits, scores, guard, room)
        for a,b in combinations(fragments, 2):
            if a[0]['selected'] == b[0]['selected']:
                continue
            ctx = pair(a, b, limits, scores, guard)
            if ctx:
                yield from controlled(db, ctx[0])
                yield from cut_plans(db, ctx[0])
                for reason, assignments, proof in chain(across(ctx[0]), pixels(db, *ctx, room)):
                    if plan := proposal(db, ctx[0], reason, assignments, proof):
                        yield plan
        for plan in short_turns(db, fragments, limits, scores, guard):
            if plan[3] in ('mask_assignment_return', 'mask_occlusion_return', 'mask_companion_return'):
                yield plan
    candidates = defaultdict(set)
    origin = {r['id']: r['scan'] for r in rows}
    for witnesses, _, _, reason, _ in plans():
        if not ordinary and not any(r['selected'] and r['id'] in witnesses and prior_view(r)
                                    and r['proof']['reason'] == reason for r in rows):
            continue
        sources = {origin[oid] for oid in witnesses}
        if sources & chosen and sources - chosen:
            candidates[frozenset(sources)].add(reason)
    used = Counter(s for group in candidates for s in group)
    for group in candidates:
        if all(used[s] == 1 for s in group):
            if body_only is not None and candidates[group] <= BODY_ONLY:
                body_only.update(group - chosen)
            else:
                yield from group - chosen


BODY_ONLY = frozenset({'mask_occupant_return', 'mask_body_pair', 'mask_shoulder_support', 'mask_repeated_upper_body', 'mask_companion_return'})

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


def assignment(scene):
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
    if not supports:
        return
    for cue, rows in scene.by_cue.items():
        if not any(scene.decisions[r['id']].get('reason') == 'contact_birth_pending' for r in rows):
            continue
        pair = pairing(scene, cue)
        if pair:
            candidates[cue] = pair
    proposals = []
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
                    proposals.append((target, owner, [a, b], rows, proof))
    used = Counter(oid for *_, proof in proposals for oid in proof['witness_ids'])
    for target, owner, pair, rows, proof in proposals:
        if all(used[oid] == 1 for oid in proof['witness_ids']):
            for r in pair:
                accept(scene.decisions[r['id']], target, 'mask_pair_assignment', mask_assignment=proof)
            for r in rows:
                accept(scene.decisions[r['id']], owner, 'mask_supported_companion', mask_assignment=proof)

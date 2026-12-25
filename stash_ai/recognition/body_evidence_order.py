"""Offline-only body-first ordering experiment. Storage IDs are opaque."""
from collections import Counter, defaultdict
from hashlib import sha256
import json

from .body_numeric import body_similarity


def evidence(row):
    from .body_identity import quality
    q = quality(row)
    bounds = tuple(json.loads(row['geometry']).get('bounds', ()))
    support = (-(q.get('keypoints') or 0), -(min(q.get('width') or 0, q.get('height') or 0)),
               q.get('overlap') or 0)
    return (row['cue'], bounds, support, q.get('pixel_digest') or '',
            sha256(row['embedding']).digest())


def order(rows, settings, scores, guard, decisions):
    from .body_identity import anchor, independent
    keys = {r['id']:evidence(r) for r in rows}
    counts = Counter(keys.values())
    remaining = []
    for row in sorted(rows, key=lambda r: keys[r['id']]):
        if counts[keys[row['id']]] > 1:
            # There is no defensible representative of an exact same-cue tie.
            decisions[row['id']] = dict(person=None, status='withheld', role='auxiliary',
                                        reason='body_indistinguishable_copies')
        else:
            remaining.append(row)
    candidates = [r for r in remaining if anchor(r, settings)]
    edges = defaultdict(list)
    floor = max(settings['match_threshold'], settings['cohesion_threshold'])
    for i, a in enumerate(candidates):
        for j in range(i+1, min(i+9, len(candidates))):
            b = candidates[j]
            if a['cue'] == b['cue']:
                continue
            score = body_similarity(scores, a, b)
            if score < floor or not guard.allows(a, [b]) or not guard.allows(b, [a]):
                continue
            edges[i].append((-score, keys[b['id']][2], j))
            edges[j].append((-score, keys[a['id']][2], i))
    best = {}
    for i, options in edges.items():
        options.sort()
        neg, _, j = options[0]
        # An alternative in the same frame can change the owner. Never
        # promote either pairing on a numerical tie or an insufficient lead.
        if any(candidates[k]['cue'] == candidates[j]['cue'] and
               (other == neg or other-neg < settings['ambiguity_margin'])
               for other, _, k in options[1:]):
            continue
        best[i] = j
    pairs = []
    for i, j in best.items():
        if i < j and best.get(j) == i and len(independent([candidates[i], candidates[j]], settings)) == 2:
            pairs.append((edges[i][0][0], keys[candidates[i]['id']][2], i, j))
    first = [candidates[k] for _, _, i, j in sorted(pairs) for k in (i, j)]
    seen = {r['id'] for r in first}
    return first + [r for r in remaining if r['id'] not in seen]

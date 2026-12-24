"""Offline sensitivity replay for small frozen appearance banks.

Use the same in-memory rows, settings, guard and query as FrozenSeeds. No
production policy switch, new models or changes to the immutable source rows.
"""
from stash_ai.recognition.body_numeric import body_similarity, pixel
from stash_ai.recognition.body_seed_modes import FrozenSeeds


def dispersed(rows, scores):
    """Select the most distant pair first, then maximize distance to the set."""
    if len(rows) < 3 or len(rows) > 16:
        return rows
    items = sorted(rows, key=lambda r: (pixel(r) or '', r['id']))
    pairs = {(i, j): body_similarity(scores, a, b) for i, a in enumerate(items)
             for j, b in enumerate(items) if i < j}
    order = list(min(pairs, key=pairs.get))
    while len(order) < len(items):
        order.append(min((i for i in range(len(items)) if i not in order),
                         key=lambda i: max(pairs[min(i,j), max(i,j)] for j in order)))
    return [items[i] for i in order]


def compare(seeds, scores, settings, guard, query):
    def winner(source):
        ranked = FrozenSeeds(source, scores, settings).rank(query, guard)
        for mean, _, owner, _, valid, _ in ranked:
            if valid:
                rival = max((r[5] for r in ranked if r[2] != owner), default=-1.)
                return owner if mean-rival >= settings['ambiguity_margin'] else None
    original = winner(seeds)
    trial = winner({p: dispersed(rows, scores) for p, rows in seeds.items()})
    return dict(original=original, dispersed=trial, changed=original != trial)

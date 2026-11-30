"""Find a new false join involving a conflicted labelled appearance."""
from collections import Counter, defaultdict


def _disjoint_example(root, excluded):
    # Skip a whole prefix as soon as its baseline owner or truth rules out a join.
    stack = [iter(root.items())]
    while stack:
        for key, child in stack[-1]:
            if key is None:
                return child
            if key not in excluded:
                stack.append(iter(child.items()))
                break
        else:
            stack.pop()
    return None


def _new_pair(peers, owners):
    # Within one finalist owner, two appearances are a new false join exactly
    # when they have different truths and no baseline owner in common. Include
    # truth as a separate kind of key so a single disjointness query tests both.
    examples, conflicted = {}, {}
    for appearance in peers:
        before, after = owners[appearance]
        keys = frozenset(('owner', owner) for owner in before) | {('truth', appearance[2])}
        examples.setdefault(keys, appearance)
        if len(before) > 1 or len(after) > 1:
            conflicted.setdefault(keys, appearance)
    if not conflicted or len(examples) < 2:
        return None

    # Store one example per distinct key set. Frequent keys near the root
    # prune large unchanged groups even if each label has additional owners.
    frequency = Counter(key for keys in examples for key in keys)
    root = {}
    for keys, appearance in examples.items():
        node = root
        for key in sorted(keys, key=lambda key: (-frequency[key], key)):
            node = node.setdefault(key, {})
        node[None] = appearance
    for keys, appearance in conflicted.items():
        peer = _disjoint_example(root, keys)
        if peer is not None:
            return sorted((appearance, peer))
    return None


def conflicted_join_witness(labels, locations, baseline, finalist):
    """Return one newly joined pair of different truths, or None."""
    owners = defaultdict(lambda: (set(), set()))
    for oid, truth in labels.items():
        before, after = owners[(*locations[oid], truth)]
        old, new = baseline[oid]['accepted_identity'], finalist[oid]['accepted_identity']
        if old is not None:
            before.add(old)
        if new is not None:
            after.add(new)

    relevant = {owner for before, after in owners.values() if len(before) > 1 or len(after) > 1
                for owner in after}
    by_owner = defaultdict(list)
    for appearance, (_, after) in owners.items():
        for owner in sorted(after & relevant):
            by_owner[owner].append(appearance)
    for peers in by_owner.values():
        if len(peers) > 1:
            pair = _new_pair(peers, owners)
            if pair:
                return [dict(scene=scene, cue=cue, truth=truth) for scene, cue, truth in pair]
    return None

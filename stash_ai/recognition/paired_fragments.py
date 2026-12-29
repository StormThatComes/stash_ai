"""Preserve local lineage for occluded, non-reference body observations."""

from collections import defaultdict
from itertools import combinations
from uuid import NAMESPACE_URL, uuid5

from .contact_corroboration import frame, quality
from .contact_pair_confirmation import blocker, retained_views


def _candidate(row, proof):
    from .contact_face_evidence import ownership_conflict

    if (
        proof.get("status") != "withheld"
        or proof.get("reason") != "body_anchor_keypoint_rules"
        or proof.get("person")
        or proof.get("anonymous_fragment")
        or proof.get("fragment")
        or proof.get("view_exclusion")
        or (proof.get("track_blocker") or {}).get("reason") not in (None, "no_face_root")
        or row.get("rejected")
        or row.get("face")
        or row.get("face_person")
    ):
        return False
    q = quality(row)
    link = q.get("contact_face_evidence")
    return not q.get("query_only") and not (link and ownership_conflict(link))


def _area(row):
    q = quality(row)
    return (q.get("width") or 0) * (q.get("height") or 0)


def preserve(confirmation, decisions, independent, cuts):
    """Only unanimous, independent cliques become anonymous fragments.

    Limit nominations to two foreground positions in each cue. Every rival,
    including an ineligible or background row, still participates in the
    comparison. Never assign a person or promote a member to a reference.
    """
    settings = confirmation.settings
    limit = min(12, settings.get("contact_max_cues", 12))
    required = max(3, settings["min_support"])
    if required > limit:
        return
    by_frame = confirmation.by_frame
    audit = confirmation.audit
    floor = max(settings["match_threshold"], settings["cohesion_threshold"])
    blocked = set(cuts)
    leaders = {}
    for key, rows in by_frame.items():
        if not 2 <= len(rows) <= 16:
            continue
        ranked = sorted(rows, key=lambda r: (-_area(r), r["id"]))
        if len(ranked) > 2 and _area(ranked[1]) == _area(ranked[2]):
            continue
        leaders[key] = [
            r for r in ranked[:2]
            if _area(r) and _candidate(r, decisions[r["id"]])
        ]
    views = {}

    def connected(a, b):
        peers = by_frame[frame(a)] + by_frame[frame(b)]
        for r in peers:
            if r["id"] not in views:
                views[r["id"]] = retained_views(r)
        return audit.pair(a, b, peers, views, floor)["passes"]

    neighbors = defaultdict(set)
    rows = {}
    for (scan, cue), left in leaders.items():
        if cue + 1 in blocked:
            continue
        for a in left:
            for b in leaders.get((scan, cue + 1), ()):
                # Check adjacency when constructing the chain, not while
                # verifying its complete clique (which includes long edges).
                if blocker((a, b), blocked, confirmation.occupied, confirmation.split):
                    continue
                if connected(a, b):
                    i, j = a["id"], b["id"]
                    rows[i], rows[j] = a, b
                    neighbors[i].add(j)
                    neighbors[j].add(i)

    while neighbors:
        todo = [next(iter(neighbors))]
        component = []
        while todo:
            i = todo.pop()
            if i in neighbors:
                component.append(rows[i])
                todo.extend(neighbors.pop(i))
        if not required <= len(component) <= limit:
            continue
        group = sorted(component, key=frame)
        if len({frame(r) for r in group}) != len(group):
            continue
        if len(independent(group, settings)) != len(group):
            continue
        if not all(connected(a, b) for a, b in combinations(group, 2)):
            continue
        key = str(uuid5(NAMESPACE_URL, "paired-fragment:" + ",".join(r["id"] for r in group)))
        for r in group:
            decisions[r["id"]].update(
                anonymous_fragment=key,
                paired_fragment=dict(
                    support=len(group),
                    pairs=len(group) * (len(group) - 1) // 2,
                    threshold=floor,
                    margin=audit.margin,
                    first=group[0]["cue"],
                    last=group[-1]["cue"],
                ),
            )

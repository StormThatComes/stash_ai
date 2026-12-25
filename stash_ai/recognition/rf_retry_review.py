"""Bounded local RF hints and atomic comparisons of two collected frames."""

import math
from .rf_instances import iou


def shortlist(size, primary, weak):
    """Return indices in the weak pool. Primaries never consume the two reserve slots."""
    area = math.prod(size)
    if area <= 0:
        return []

    def weight(box, score):
        x, y, r, b = box
        if not math.isfinite(score) or min(r - x, b - y) < min(100, min(size) * 0.2):
            return 0.0
        fraction = (r - x) * (b - y) / area
        return float(score) * math.sqrt(fraction) if fraction >= 0.06 else 0.0

    weights = [weight(*item) for item in weak]
    ranked = sorted(
        (i for i, w in enumerate(weights) if w > 0), key=lambda i: -weights[i]
    )
    neighbours = [*primary, *(weak[i][0] for i in ranked)]
    kept = []
    for i in ranked:
        box = weak[i][0]
        if any(iou(box, p) >= 0.8 for p in [*primary, *(weak[k][0] for k in kept)]):
            continue
        if any(0.03 <= iou(box, p) < 0.8 for p in neighbours):
            kept.append(i)
            if len(kept) == 2:
                break
    return kept


def compare(original, trial, score_floor=0.5):
    """Evaluate every owner, including bystanders. Results never splice two frames."""

    def index(rows):
        result = {tuple(r["bounds"]): r for r in rows}
        if len(result) != len(rows):
            raise ValueError("ambiguous detector bounds")
        return result

    old, new = index(original), index(trial)
    losses = {k: [] for k in ("mask", "admission", "anchor", "clean", "joints")}
    owners = []
    for box, previous in old.items():
        current = new.get(box)
        for key in ("mask", "admission", "anchor", "clean"):
            if previous[key] and not (current and current[key]):
                losses[key].append(box)
        delta = current["joints"] - previous["joints"] if current else None
        owners.append(dict(bounds=box, previous=previous["joints"], delta=delta))
        if previous["admission"] and delta is not None and delta <= -3:
            losses["joints"].append(box)
    additions = [
        b
        for b, r in new.items()
        if b not in old
        and r["score"] <= score_floor
        and r["admission"]
        and r["mask"]
        and r["separated"]
    ]
    soft = bool(additions) and not any(
        losses[k] for k in ("mask", "admission", "anchor", "clean")
    )
    return dict(
        soft=soft,
        strict=soft and not losses["joints"],
        owners=owners,
        losses=losses,
        query_only=additions,
    )


def describe(record, settings, *, valid):
    from .person_anchor import anchor_gate
    from .contact_anchors import crowded_link

    gate = anchor_gate(
        record, settings["identities"], collection=settings["collection"]
    )
    p = record["person"]
    ref = p["pose_refinement"]
    return dict(
        bounds=ref["detector_bounds"],
        score=p["score"],
        mask=bool(valid),
        admission=record["identity_rejection"] is None,
        anchor=bool(gate["eligible"]),
        separated=bool(ref.get("separated")),
        joints=record["quality"]["keypoints"],
        clean=bool(gate["eligible"] and not crowded_link(record["quality"])),
    )

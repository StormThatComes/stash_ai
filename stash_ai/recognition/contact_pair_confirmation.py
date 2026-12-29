"""Confirm only pre-existing local cores with independent, paired body evidence."""

from collections import defaultdict
import json

from .contact_corroboration import Audit, Views, frame, quality
from .paired_body_banks import _pair


def _charge(query, reference, *, reciprocal=False):
    """Count one cosine, including a failed challenge or a repeated edge."""
    from .paired_consumers import compared, reserve

    if not reserve(1):
        return False
    compared(query, (reference["id"],))
    if reciprocal:
        # The same scalar serves as the positive score in both directions.
        compared(reference, (query["id"],))
    return True


def retained_views(row):
    if not row.get("_paired_input"):
        return None
    pair = _pair(row)
    if pair is None:
        return None
    record = json.loads(row["quality"])
    body = record.get("person", {})
    probe = record.get("quality", {}).get("foreground_probe") or {}
    if probe.get("mode") != "paired_contact" or not probe.get("mask_digest"):
        return None
    source = record["quality"].get("embedding_foreground")
    if probe.get("source") != source or probe.get("alternate") != {
        "full": "validated_mask",
        "masked": "full",
    }.get(source):
        return None
    ref = body.get("pose_refinement", {})
    if not ref.get("mask_valid") or probe.get("status") not in (
        "consistent",
        "inconsistent",
        "rival",
    ):
        return None
    return Views(
        pair[0],
        lambda: pair[1],
        row["id"],
        probe["mask_digest"],
        body.get("score") or 0.0,
        bool(ref.get("separated")),
        owner_resolved=probe["status"] == "consistent"
        and not row.get("_contact_correction"),
    )


def blocker(ordered, cuts=(), occupied=(), split=()):
    """Two encodings of the same pixels cannot fill an unchecked transition."""
    from .cue_origin import consecutive

    previous = None
    for row in ordered:
        q = quality(row)
        review = q.get("contact_review") or {}
        signals = review.get("signals") or ()
        if (row["id"] in occupied or row["id"] in split or review.get("risk") == "corroborated"
                or set(signals).intersection({"extra_head", "foreign_torso", "multiple_face_regions"})):
            return "contact_occupancy"
        # A leading source gap can hide the other end of a turn. Keep the
        # deferred group available to the ordinary mask/occlusion pass.
        if (q.get("source_gap") is not False or type(q.get("source_cue")) is not int
                or type(q.get("view_shot")) is not int):
            return "contact_continuity"
        if previous is not None:
            before, prev = previous
            if (row["scan"] != before["scan"] or row["cue"] != before["cue"] + 1
                    or row["cue"] in cuts or q["view_shot"] != prev["view_shot"]
                    or q.get("transition_verified") is not True or not consecutive(prev, q)):
                return "contact_continuity"
        previous = row, q


class Confirmation:
    def __init__(self, rows, settings, *, record=None):
        info = record or {}
        self.cuts = frozenset(info.get("cut_starts", ()))
        self.occupied = info.get("unsupported_heads", {})
        self.split = info.get("split_masks", {})
        self.by_frame = defaultdict(list)
        for row in rows:
            self.by_frame[frame(row)].append(row)
        self.settings = settings
        self.audit = Audit(
            retained_views,
            "retained-v1",
            charge=_charge,
            margin=max(0.03, settings.get("ambiguity_margin", 0)),
        )

    def check(self, group, independent, birth_ready):
        # Never skip a difficult member to fit a comparison budget.
        if len(group) > self.settings.get("contact_max_cues", 12):
            return dict(confirmed=False, reason="window_limit")
        if len(group) < max(2, self.settings["min_support"]):
            return dict(confirmed=False, reason="insufficient_support")
        voters = list(independent(group, self.settings))
        if len(voters) != len(group):
            return dict(confirmed=False, reason="dependent_samples")
        blocked = blocker(sorted(group, key=frame), self.cuts, self.occupied, self.split)
        if blocked:
            return dict(confirmed=False, reason=blocked)
        competitors = [
            candidate
            for key in sorted({frame(r) for r in group})
            for candidate in self.by_frame[key]
        ]
        result = self.audit.evaluate(
            group, competitors, self.settings, independent, birth_ready
        )
        edges = result["pairs"]
        veto = next((edge for edge in edges if not edge["passes"]), None)
        summary = dict(
            confirmed=result["dual"],
            reason=veto["reason"] if veto else result["reason"],
            pairs=len(edges),
            margin=self.audit.margin,
            threshold=result["threshold"],
        )
        if veto is not None:
            summary["veto"] = veto
        elif edges:
            summary["weakest"] = min(
                edges,
                key=lambda edge: min(
                    edge[v][d]["margin"]
                    for v in ("rgb", "masked")
                    for d in ("forward", "reverse")
                ),
            )
        return summary

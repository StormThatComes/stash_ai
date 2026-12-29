"""Confirm only pre-existing local cores with independent, paired body evidence."""

from collections import defaultdict
import json

from .contact_corroboration import Audit, Views, frame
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


class Confirmation:
    def __init__(self, rows, settings):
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

"""Audit precomputed detector links. Manual labels are scoring data only."""

from collections import Counter
import json
from pathlib import Path


def funnel(observations, quality, detector, floor=0.55):
    counts = Counter(targets=len(observations))
    conflicts = []
    for row in observations:
        link = row["faces"].get(detector + str(floor))
        if not link:
            counts["not_detected"] += 1
            continue
        counts["detected"] += 1
        key = (
            detector + row["key"].removesuffix(row["label"]) + "_" + str(link["index"])
        )
        record = quality.get(key)
        rejection = record.get("rejected", "unknown") if record else "unknown"
        if link["result"] in ("rival", "outside"):
            conflicts.append(
                dict(
                    target=row["key"],
                    linked=link["body"],
                    face_rejection=rejection,
                    body_rejection=row.get("rej"),
                    owner=link["result"],
                )
            )
        if rejection is not None:
            counts[rejection] += 1
            continue
        counts["face_pass"] += 1
        if not row["found"]:
            counts["body_absent"] += 1
        elif row["rej"] is not None:
            counts["body_rejected"] += 1
        elif link["result"] != "correct":
            counts["unresolved_link"] += 1
        else:
            counts["linked_after_filters"] += 1
    return dict(counts=counts, conflicts=conflicts)


def compare(pairs, threshold=0.246071):
    detectors = sorted({trial["key"] for trial in pairs})
    trials = {}
    for trial in pairs:
        tier = trials.setdefault(str(trial["t"]), {})
        for pair in trial["scores"]:
            key = " / ".join(sorted((pair["a"], pair["b"])))
            margins = tier.setdefault(key, dict(same=pair["same"], margins={}))[
                "margins"
            ]
            margins[trial["key"]] = round(pair["cos"] - threshold, 8)
    for tier in trials.values():
        for row in tier.values():
            votes = sum(v >= 0 for v in row["margins"].values())
            row.update(votes=votes, review=0 < votes < len(detectors))
    return trials


def audit(directory):
    def read(name):
        return json.loads((directory / (name + ".json")).read_text(encoding="utf-8"))

    obs, quality, retries, pairs = map(
        read, ("obs_base", "facequality", "meshretry", "face_pairs")
    )
    gates = {}
    for tag in (
        "corroborate_base_one_1_0",
        "corroborate_base_two_1_0",
        "gated_base_one_0",
        "gated_base_two",
    ):
        if (directory / (tag + ".json")).is_file():
            d = read(tag)
            gates[tag] = {k: d[k] for k in ("tp", "fp", "bad")}
    return dict(
        funnels={
            key: funnel(obs, quality, key) for key in sorted({p["key"] for p in pairs})
        },
        missing_visibility=Counter(r["reason"] for r in retries.values()),
        retry_outcome=Counter(
            r["skip"] or r["result"] or "unknown" for r in retries.values()
        ),
        alignment_only=compare(pairs),
        replay=gates,
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(json.dumps(audit(parser.parse_args().directory), indent=2))

"""Compare owner-specific point checks, final mask validation and replay outcomes."""

import json
from pathlib import Path


def proposals(frames, floor):
    hits = {}
    count = 0
    complete = set()
    for frame in frames:
        owners = set()
        for proposal in frame["m"]:
            if proposal["s"] < floor:
                continue
            count += 1
            if sum(proposal["point"]) != 1:
                continue
            owner = "AB"[proposal["point"].index(True)]
            key = frame["f"] + owner
            hits.setdefault(key, []).append(
                dict(query=proposal["id"], score=proposal["s"])
            )
            owners.add(owner)
        if len(owners) == 2:
            complete.add(frame["f"])
    return hits, count, complete


def final(obs):
    return {r["key"] for r in obs if r.get("mask") == "target"}


def change(a, b):
    return dict(before=len(a), after=len(b), lost=sorted(a - b), gained=sorted(b - a))


def loss(row):
    if not row["found"]:
        return "detector_or_assignment"
    if row.get("mask") in ("both", "rival", "neither"):
        return "ownership_" + row["mask"]
    return row.get("maskreason") or row.get("maskstatus") or "unresolved"


def audit(folder):
    def read(name):
        return json.loads((folder / (name + ".json")).read_text(encoding="utf-8"))

    large, other, obs = map(read, ("seg_l", "seg_xx", "obs_base"))
    primary, cost, pairs = proposals(large, 0.45)
    accepted = final(obs)
    expected = {r["key"] for r in obs}
    if expected != {f["f"] + label for f in large for label in "AB"} or len(obs) != len(
        expected
    ):
        raise ValueError("incomplete target denominator")
    failed = [
        dict(key=r["key"], reason=loss(r), proposals=primary[r["key"]])
        for r in obs
        if r["key"] in primary and r["key"] not in accepted
    ]
    result = dict(
        targets=len(expected),
        primary_cost=cost,
        primary_hits=len(primary),
        validated=len(accepted),
        lost_after_proposal=failed,
        trials={},
    )
    for name, pool, floor in [
        ("secondary", large, 0.35),
        ("larger", other, 0.45),
        ("test", large, 0.45),
    ]:
        if {f["f"] for f in pool} != {f["f"] for f in large}:
            raise ValueError("different trial frames")
        candidates, calls, both = proposals(pool, floor)
        row = result["trials"][name] = dict(
            raw_points=change(set(primary), set(candidates)),
            full_frames=change(pairs, both),
            proposal_delta=calls - cost,
            validated=None,
            rebuild=None,
        )
        if (folder / f"obs_{name}.json").exists():
            trial = read("obs_" + name)
            if len(trial) != len(expected) or {r["key"] for r in trial} != expected:
                raise ValueError("incomplete trial")
            row["validated"] = change(accepted, final(trial))
        tag = "trial" if name == "test" else name
        if (folder / f"replay_15_{tag}.json").exists():
            replay = read("replay_15_" + tag)
            row["rebuild"] = {k: replay[k] for k in ("accepted", "anchors", "tp", "fp")}
    return result


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(json.dumps(audit(parser.parse_args().directory), indent=2))

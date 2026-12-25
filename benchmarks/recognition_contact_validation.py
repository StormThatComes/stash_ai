"""Audit local recognition trials against a frozen two-person contact manifest."""

from collections import defaultdict, Counter
from itertools import combinations
from pathlib import Path
import argparse
import hashlib
import json

from .recognition_contact_geometry import geometry, context, decode_window


def signature(value):
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=True, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def labels(scenes):
    return {
        f["id"] + p: (s["id"], p, f["id"])
        for s in scenes
        for f in s["frames"]
        for p in "AB"
    }


def partition(members):
    clusters = defaultdict(list)
    for key, group in members.items():
        if group is not None:
            clusters[group].append(key)
    return sorted(sorted(cluster) for cluster in clusters.values())


def score(scenes, members):
    truth = labels(scenes)
    groupings = partition(members)
    subjects = defaultdict(set)
    denominator = sum(len(s["frames"]) * (len(s["frames"]) - 1) for s in scenes)
    same = sum(len(s["frames"]) for s in scenes)
    good, bad, co = [], [], []
    mixed = outside = extra = off_scene = background_pairs = 0
    for i, group in enumerate(groupings):
        found = [x for x in group if x in truth]
        identities = {truth[k][:2] for k in found}
        for target in identities:
            subjects[target].add(i)
        mixed += int(len(identities) > 1)
        extra += len(group) - len(found)
        background = len(group) - len(found)
        outside += len(found) * background
        background_pairs += background * (background - 1) // 2
        for a, b in combinations(found, 2):
            s, p, f = truth[a]
            other, q, g = truth[b]
            if s != other:
                off_scene += 1
                continue
            (good if p == q else co if f == g else bad).append([a, b])
    assigned = sum(members.get(k) is not None for k in truth)
    return dict(
        targets=len(truth),
        assigned=assigned,
        coverage=assigned / len(truth) if truth else None,
        subjects=2 * len(scenes),
        missing=2 * len(scenes) - len(subjects),
        fragmented=sum(len(x) > 1 for x in subjects.values()),
        mixed=mixed,
        possible=denominator,
        tp=len(good),
        lost=denominator - len(good),
        positive=sorted(good),
        same_frame_negatives=same,
        copresent=sorted(co),
        cross_frame_negatives=denominator,
        fp=len(bad) + len(co),
        cross_errors=sorted(bad),
        off_scene=off_scene,
        unlabelled_assignments=extra,
        links_to_unlabelled=outside,
        unlabelled_pairs=background_pairs,
    )


def config(trial, name):
    options = trial.get("options", {})
    policy = dict(
        version=1,
        mode=trial.get("mode"),
        options=options,
        anchors=options.get(
            "anchor_keypoint_rules",
            "configured" if trial.get("strict", True) else "torso",
        ),
        defer=options.get("defer_contact_births", True),
        clean=options.get("contact_birth_support", 2),
        mask=trial.get("vector", "z"),
        corroboration=trial.get(
            "body_view", "dual" if "face_requirement" in trial else "baseline"
        ),
        face=trial.get("face_requirement", trial.get("detector", "off")),
        face_floor=trial.get("minimum", 0.246071),
        face_mask_required=trial.get("maskcheck", "face_requirement" in trial),
        region_variant=trial.get("regions"),
        mutual_margin=trial.get(
            "mutual_margin",
            0.03 if ("face_requirement" in trial or "body_view" in trial) else None,
        ),
        quality=trial.get("gated_face", False),
        supplement=trial.get("landmark_evidence", False),
        fallback=trial.get("fallback"),
        quarantine=trial.get("quarantine", False),
        noextras=trial.get("noextras", False),
        settings_digest=trial.get("settings_digest"),
    )
    return dict(name=name, policy=policy, policy_id=signature(policy))


def sources(scenes):
    # Connected components over recordings and any independently supplied shared cast identifiers.
    groups = [{s["source"]} for s in scenes]
    by_cast = defaultdict(set)
    for scene in scenes:
        for actor in scene.get("cast_ids", []):
            by_cast[actor].add(scene["source"])
    result = []
    for group in groups + list(by_cast.values()):
        keep = []
        for old in result:
            if old & group:
                group |= old
            else:
                keep.append(old)
        result = keep + [group]
    return sorted(sorted(g) for g in result)


def folds(scenes, sets):
    origins = {f["id"]: s["source"] for s in scenes for f in s["frames"]}

    def origin(oid):
        frame = oid.rsplit("_", 1)[0] if oid.rsplit("_", 1)[0] in origins else oid[:-1]
        return origins[frame]

    grid = [
        v + str(t)
        for v in ("raw", "mask", "avg", "both")
        for t in (0.32, 0.360113, 0.4, 0.42, 0.46, 0.5)
    ]

    def recording(edge):
        a, b = edge.split("~")
        if origin(a) != origin(b):
            raise ValueError("trial edge spans recordings")
        return origin(a)

    histogram = {
        k: [
            Counter(recording(e) for e in sets[k][kind])
            for kind in ("good", "bad", "unlabelled")
        ]
        for k in grid
    }

    def counts(key, subset):
        return tuple(sum(values[src] for src in subset) for values in histogram[key])

    result = []
    for hold in sources(scenes):
        train = set(origins.values()) - set(hold)
        if not train:
            continue

        def utility(k):
            tp, fp, other = counts(k, train)
            return tp - 5 * fp, -fp, -other

        best = max(grid, key=utility)
        tp, fp, other = counts(best, hold)
        possible = sum(
            len(s["frames"]) * (len(s["frames"]) - 1)
            for s in scenes
            if s["source"] in hold
        )
        result.append(
            dict(
                hold=hold,
                train=sorted(train),
                selected=best,
                tp=tp,
                fp=fp,
                unlabelled=other,
                possible=possible,
                missed=possible - tp,
                baseline_tp=counts("raw0.360113", hold)[0],
            )
        )
    return result


def compare_orders(data, names, scenes):
    baseline = data.get(names[0])
    if not baseline:
        return None
    truth = labels(scenes)

    def selected(row):
        return partition({k: v for k, v in row["members"].items() if k in truth})

    ref = selected(baseline)
    missing = [n for n in names if n not in data]
    different = [n for n in names if n in data and selected(data[n]) != ref]
    return dict(
        stable=not missing and not different,
        missing=missing,
        different=different,
        all_members_changed=[
            n
            for n in names
            if n in data
            and partition(data[n]["members"]) != partition(baseline["members"])
        ],
    )


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def audit(root, *, second=None, windows=None):
    manifest = read(root / "manifest.json")
    scenes = manifest["scenes"]
    frames = [f for s in scenes for f in s["frames"]]
    if len(set(f["id"] for f in frames)) != len(frames):
        raise ValueError("duplicate frame id")
    main = [
        s
        for s in scenes
        if not s.get("control", s.get("section") in ("Kontrola", "Control"))
    ]
    folder = root / "data"
    sets = read(folder / "pairs_base.json")["sets"]
    inputs = {
        p.stem: read(p)
        for p in folder.glob("*.json")
        if p.stem.startswith(
            ("replay_", "corroborate_", "gated_", "witness_", "support_")
        )
    }
    data = {n: v for n, v in inputs.items() if isinstance(v, dict) and "members" in v}
    prefix = "replay_" + str(len(scenes)) + "_"
    base = prefix + "base"
    if base not in data:
        raise ValueError("missing baseline")
    trials = {}
    target_keys = set(labels(main))
    for name, row in data.items():
        m = row["members"]
        restricted = {k: v for k, v in m.items() if k in target_keys}
        trials[name] = dict(
            **config(row, name), all=score(scenes, m), main=score(main, restricted)
        )
    thresholds = []
    for t in (0.32, 0.360113, 0.4, 0.42, 0.46, 0.5):
        name = base if t == 0.360113 else prefix + "th" + str(round(t * 100))
        raw = sets["raw" + str(t)]
        end = trials.get(name, {}).get("all")
        thresholds.append(
            dict(
                threshold=t,
                raw_tp=raw["tp"],
                raw_fp=raw["fp"],
                final={k: end[k] for k in ("tp", "fp", "missing", "lost")}
                if end
                else None,
            )
        )
    order = {
        k: compare_orders(data, names, scenes)
        for k, names in dict(
            baseline=[base] + [prefix + "id" + str(i) for i in range(1, 5)],
            dual=["corroborate_base_one_1_" + str(i) for i in range(5)],
            gated=["gated_base_one_" + str(i) for i in range(5)],
        ).items()
    }
    reference = (folder / "reference.txt").read_text()
    proposals = read(folder / "proposals.json")
    geom = geometry(frames, reference, proposals)
    review = read(folder / "graph_base.json")
    warnings = sorted(
        (
            e
            for e in review["edges"]
            if e["ok"]
            and e["truth"] is False
            and min(e["sim"].get(k, -1) for k in ("raw", "mask")) >= 0.360113
        ),
        key=lambda r: -min(r["sim"]["raw"], r["sim"]["mask"]),
    )
    held = folds(scenes, sets)
    result = dict(
        manifest=signature(manifest),
        reference=signature(reference),
        trials=trials,
        orders=order,
        thresholds=thresholds,
        folds=held,
        geometry=geom,
        review=warnings,
        second=None,
        windows=[],
        raw_controls={
            k: sets[k]
            for k in (
                "same_raw0.360113",
                "same_mask0.360113",
                "raw0.360113",
                "mask0.360113",
                "sep0.360113",
                "mutual_mask0.03",
            )
        },
    )
    if second:
        other = geometry(frames, second.read_text(), proposals)
        result["second"] = dict(
            digest=signature(second.read_text()),
            changes=[
                dict(
                    frame=a["frame"],
                    threshold=a["threshold"],
                    first=a["primary"],
                    second=b["primary"],
                )
                for a, b in zip(geom, other, strict=True)
                if a["primary"] != b["primary"]
            ],
        )
    if windows:
        by_id = {s["id"]: s for s in scenes}
        for item in read(windows):
            scene = by_id[item["scene"]]
            window = context(
                dict(scene, control=scene not in main), item["start"], item["end"]
            )
            records = decode_window(windows.parent / item["video"], window)
            result["windows"].append(dict(**window, frames=records))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--second", type=Path)
    parser.add_argument("--windows", type=Path)
    print(json.dumps(audit(**vars(parser.parse_args())), indent=2))

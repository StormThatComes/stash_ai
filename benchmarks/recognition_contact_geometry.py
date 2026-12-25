"""Independent attribution of two labelled people, with ambiguity and context checks."""

from itertools import product
from pathlib import Path
import math
import subprocess


def overlap(a, b):
    def area(x):
        return max(0, x[2] - x[0]) * max(0, x[3] - x[1])

    common = area((max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])))
    return common / (area(a) + area(b) - common) if common else 0.0


def match(frame, reference, boxes, threshold):
    def pixels(values):
        return [
            v * side / 100
            for v, side in zip(values, [frame["width"], frame["height"]] * 2)
        ]

    points = [pixels(frame[k]) for k in "AB"]
    refs = [pixels(reference[:4]), pixels(reference[4:])]
    choices = []
    for box, (x, y) in zip(refs, points, strict=True):
        if not (box[0] <= x <= box[2] and box[1] <= y <= box[3]):
            raise ValueError("point outside annotation")
        eligible = {
            i: overlap(box, b)
            for i, b in enumerate(boxes)
            if b[0] <= x < b[2] and b[1] <= y < b[3] and overlap(box, b) >= threshold
        }
        choices.append(eligible)
    assignments = []
    for pair in product(*[[*c, None] for c in choices]):
        if pair[0] is not None and pair[0] == pair[1]:
            continue
        count = sum(i is not None for i in pair)
        score = sum(d.get(i, 0.0) for d, i in zip(choices, pair))
        assignments.append((count, score, pair))
    assignments.sort(key=lambda t: t[:2], reverse=True)
    count, score, primary = assignments[0]
    alternative = next((x for x in assignments[1:] if x[0] == count), None)
    return dict(
        frame=frame["id"],
        threshold=threshold,
        points=points,
        reference=refs,
        boxes=boxes,
        matched=count,
        primary=primary,
        ious=choices,
        alternative=alternative[2] if alternative else None,
        margin=score - alternative[1] if alternative else None,
        contested=bool(choices[0].keys() & choices[1].keys()),
    )


def geometry(frames, refs, proposals):
    annotations = {}
    for line in refs.splitlines():
        key, *coords = line.split()
        if key in annotations or len(coords) != 8:
            raise ValueError("invalid annotation row")
        annotations[key] = [float(x) for x in coords]
    boxes = {r["f"]: [r["boxes"][i] for i in r["high"]] for r in proposals}
    return [
        match(f, annotations[f["id"]], boxes[f["id"]], t)
        for f in frames
        for t in (0.3, 0.5)
    ]


def context(scene, contact_start, contact_end, *, padding=2):
    if not (
        0 <= contact_start < contact_end
        and padding > 0
        and math.isfinite(contact_end + padding)
    ):
        raise ValueError("invalid transition interval")
    return dict(
        scene=scene["id"],
        source=scene["source"],
        control=scene.get("control", False),
        before=[max(0, contact_start - padding), contact_start],
        contact=[contact_start, contact_end],
        after=[contact_end, contact_end + padding],
    )


def decode_window(path, window):
    """Measure every decoded frame, never request audio or store source frames."""
    start = window["before"][0]
    stop = window["after"][1]
    command = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-seek_timestamp",
        "1",
        "-ss",
        str(start),
        "-i",
        str(Path(path).resolve()),
        "-t",
        str(stop - start),
        "-map",
        "0:v:0",
        "-an",
        "-sn",
        "-threads",
        "1",
        "-fps_mode",
        "passthrough",
        "-f",
        "framehash",
        "-hash",
        "sha256",
        "-",
    ]
    lines = subprocess.run(
        command, check=True, capture_output=True, text=True
    ).stdout.splitlines()
    rate = None
    records = []
    for line in lines:
        if line.startswith("#tb 0:"):
            a, b = line.split()[-1].split("/")
            rate = int(a) / int(b)
        elif line and not line.startswith("#"):
            tokens = line.split(",")
            timestamp = start + int(tokens[2]) * rate
            region = (
                "before"
                if timestamp < window["contact"][0]
                else "contact"
                if timestamp < window["contact"][1]
                else "after"
            )
            records.append(
                dict(sec=timestamp, region=region, digest=tokens[-1].strip())
            )
    if {r["region"] for r in records} != {"before", "contact", "after"}:
        raise ValueError("incomplete transition context")
    return records

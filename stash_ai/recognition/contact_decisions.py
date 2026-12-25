"""Apply private offline review decisions to exactly the clip that was shown."""

from hashlib import sha256
import json
import re


def fingerprint(tracks):
    encoded = json.dumps(tracks, ensure_ascii=True, sort_keys=True, allow_nan=False)
    return sha256(encoded.encode("ascii")).hexdigest()


def _read(path, limit):
    with path.open("rb") as file:
        data = file.read(limit + 1)
    if len(data) > limit:
        raise ValueError("contact input too large")
    result = json.loads(data)
    if not isinstance(result, dict):
        raise ValueError("expected a contact JSON object")
    return result


def _regions(row, decision):
    if decision["action"] == "outline":
        from .contact_outlines import outlines

        return outlines(row["size"], decision.get("polygons"))
    if decision["action"] == "select":
        options = row.get("options") or {}
        rank = decision.get("pair")
        reverse = decision.get("reverse")
        if (
            type(rank) is not int
            or not 1 <= rank <= len(options.get("pairs", ()))
            or type(reverse) is not bool
        ):
            raise ValueError("invalid contact pair selection")
        ids = options["pairs"][rank - 1]
        proposals = options["proposals"]
        if (
            len(ids) != 2 or ids[0] == ids[1]
            or any(type(i) is not int or not 0 <= i < len(proposals) for i in ids)
        ):
            raise ValueError("invalid contact proposal indices")
        return [proposals[i] for i in (ids[::-1] if reverse else ids)]
    if row["status"] != "candidate" or decision["action"] not in ("keep", "swap"):
        raise ValueError("cannot keep or swap a missing contact pair")
    regions = row["regions"]
    if [r["track"] for r in regions] != [0, 1]:
        raise ValueError("invalid contact track order")
    return regions if decision["action"] == "keep" else regions[::-1]


def apply(tracks, choices):
    if (
        tracks.get("format") != "contact-tracks-v1"
        or choices.get("format") != "contact-decisions-v2"
        or choices.get("scene") != tracks.get("scene")
        or choices.get("source") != fingerprint(tracks)
    ):
        raise ValueError("review decisions do not match the source contact result")
    original, edits = tracks.get("frames"), choices.get("decisions")
    if (
        not isinstance(original, list) or not 2 <= len(original) <= 12
        or not isinstance(edits, list) or len(edits) != len(original)
    ):
        raise ValueError("expected one decision per contact frame")
    rows = []
    seen = set()
    for row, edit in zip(original, edits, strict=True):
        if (
            not isinstance(row, dict) or not isinstance(edit, dict)
            or type(edit.get("cue")) is not int or edit["cue"] < 0
            or type(row.get("cue")) is not int or row["cue"] != edit["cue"]
            or row["cue"] in seen
            or not re.fullmatch("[0-9a-f]{64}", str(edit.get("pixels")))
            or row.get("pixels") != edit["pixels"]
            or not edit.get("action")
        ):
            raise ValueError("invalid, missing or reordered contact decision")
        seen.add(row["cue"])
        size = row.get("size")
        if (
            not isinstance(size, (list, tuple)) or len(size) != 2
            or any(type(v) is not int or not 1 <= v <= 65535 for v in size)
            or size[0] * size[1] > 64_000_000
        ):
            raise ValueError("invalid contact dimensions")
        result = dict(
            cue=row["cue"], seconds=row["seconds"], pixels=row["pixels"], size=size,
            action=edit["action"], original_status=row["status"], regions=[],
            status="excluded",
        )
        if edit["action"] != "exclude":
            from .contact_retained import _mask

            if row["status"] == "duplicate":
                raise ValueError("a duplicate cue cannot supply independent evidence")
            for i, region in enumerate(_regions(row, edit)):
                mask = _mask(region, size)
                if not mask.any():
                    raise ValueError("empty contact silhouette")
                # A pre-review DB comparison is stale, even on a kept frame.
                item = {k: region[k] for k in ("bounds", "mask", "view", "instance", "score")}
                result["regions"].append(dict(item, track=i))
            result["status"] = "reviewed"
            if edit["action"] == "select":
                result.update(selected_pair=edit["pair"], reversed=edit["reverse"])
        rows.append(result)
    return dict(
        format="contact-reviewed-v1", scope="reviewed_clip", scene=tracks["scene"],
        source=choices["source"], frames=rows,
    )


def _compare(result, scene, config, services):
    from contextlib import closing
    from types import SimpleNamespace
    from . import contact_recovery, contact_retained

    if not scene or result["scene"] != scene:
        raise ValueError("review requires its original VTT scene")
    rows = result["frames"]
    request = SimpleNamespace(
        frame=None, scene_id=scene, link_retained=True,
        cue_index=[r["cue"] for r in rows],
    )
    provenance = {}
    with closing(contact_recovery._images(request, config, services, provenance)) as images:
        for row, (index, seconds, image) in zip(rows, images, strict=True):
            if (
                index != row["cue"]
                or seconds != row["seconds"]
                or tuple(row["size"]) != image.size
                or contact_recovery.pixel_key(image) != row["pixels"]
            ):
                raise ValueError("VTT frame differs from the original contact review")
    return contact_retained.link(config, scene, provenance["input_sha"], rows)


def execute(args, config=None, services=None):
    if args.output.exists():
        raise FileExistsError(args.output)
    tracks = _read(args.tracks, 128 * 1024**2)
    result = apply(tracks, _read(args.decisions, 1024**2))
    if getattr(args, "link_retained", False):
        result["retained"] = _compare(result, args.scene_id, config, services)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(result, file, allow_nan=False, indent=2)
        file.write("\n")
    print(f"Reviewed contact tracks written to {args.output}")
    return 0

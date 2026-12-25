"""Read-only links from contact tracks to compatible, retained body observations."""

import base64
from contextlib import closing
import json
import os

import numpy as np
from .retained_body_masks import mask_pixels


def _mask(region, size):
    return mask_pixels(base64.b64decode(region["mask"], validate=True), *size)


def _similarity(region, area, bounds, record, peer, peer_area):
    x, y, r, b = json.loads(record["geometry"])["bounds"]
    if not (0 <= x < r <= region.shape[1] and 0 <= y < b <= region.shape[0]):
        return None
    local = region[y:b, x:r]
    other = peer[y:b, x:r]
    if record["mask"] is not None:
        mask = mask_pixels(record["mask"], r - x, b - y)
        common = int(np.count_nonzero(mask & local))
        union = int(mask.sum()) + area - common
        covered = int(np.count_nonzero(mask & other)) / max(1, peer_area)
        return common / max(1, union), "mask", covered
    # No stored silhouette. Compare the candidate extent rather than the
    # foreground area, and use a stricter threshold for the box alone.
    a, c, r0, b0 = bounds
    w, h = r0 - a, b0 - c
    common = max(0, min(r, a + w) - max(x, a)) * max(0, min(b, c + h) - max(y, c))
    covered = int(np.count_nonzero(other)) / max(1, peer_area)
    return common / max(1, w * h + (r - x) * (b - y) - common), "box", covered


def _clear(row):
    for region in row["regions"]:
        region.pop("retained", None)


def match(row, records):
    """Require a unique best in both directions. Never force a missing subject."""
    _clear(row)
    regions = row["regions"]
    if row["status"] not in ("candidate", "reviewed") or len(regions) != 2:
        return
    candidates = [[], []]
    masks = [_mask(entry, row["size"]) for entry in regions]
    areas = [int(np.count_nonzero(m)) for m in masks]
    for i, entry in enumerate(regions):
        entry["retained"] = dict(result="unmatched")
        full = masks[i]
        for record in records:
            value = _similarity(
                full, areas[i], entry["bounds"], record, masks[1 - i], areas[1 - i]
            )
            if value is not None:
                candidates[i].append((*value, record))
    for i, options in enumerate(candidates):
        if not options:
            continue
        options.sort(key=lambda t: -t[0])
        score, method, covered, record = options[0]
        if score < (0.5 if method == "mask" else 0.7):
            continue
        other = max(
            (v for v, _, _, r in candidates[1 - i] if r["id"] == record["id"]), default=0.0
        )
        rival = max(other, options[1][0] if len(options) > 1 else 0.0)
        result = dict(
            result="ambiguous", method=method, iou=score, margin=score - rival
        )
        # IoU alone can be high for a dominant subject when the stored
        # mask also includes almost the entire smaller opponent.
        result["peer_coverage"] = covered
        if row["status"] == "reviewed" and method == "box":
            # A large shared rectangle cannot confirm a reviewed silhouette.
            result["reason"] = "missing_stored_mask"
        elif covered >= (0.50 if method == "mask" else 0.75):
            result["reason"] = "contains_peer"
        elif score - rival >= 0.1:
            result.update(
                result="linked",
                observation=record["id"],
                rejected=record["rejected"],
                status=record["status"],
                person=record["person"] if record["status"] == "accepted" else None,
            )
            if (
                record["status"] == "withheld"
                and "fragment" in record.keys() and record["fragment"]
            ):
                result["anonymous_fragment"] = record["fragment"]
        regions[i]["retained"] = result


def _owners(rows):
    owners = [set(), set()]
    for row in rows:
        for entry in row["regions"]:
            person = entry.get("retained", {}).get("person")
            if person:
                owners[entry["track"]].add(person)
    conflicts = bool(owners[0] & owners[1]) or any(len(ids) > 1 for ids in owners)
    return dict(
        accepted_owners=[sorted(values) for values in owners], conflict=conflicts
    )


def link(config, scene, fingerprint, rows):
    from . import body_identity, body_observations
    from .fragmentation_report import _open_readonly
    from .models import namespace
    from .run import instance_scope
    from .scanning import scan_identity
    from .scan_heads import predicate

    for row in rows:
        _clear(row)
    scope = instance_scope(os.getenv("STASH_URL", "http://localhost:9999"))
    ns = namespace(config)
    with closing(_open_readonly(config.database)) as db:
        head = db.execute(
            "SELECT id,input_sha,policy_sha,status FROM scans s WHERE s.scene=? AND s.namespace=? AND s.scope=? AND "
            + predicate(),
            (scene, ns, scope),
        ).fetchone()
        if (
            not head
            or head["status"] != "complete"
            or head["input_sha"] != fingerprint
            or head["policy_sha"] != scan_identity(config, ns)
        ):
            return dict(status="incompatible_scan")
        if not body_observations.available(db):
            return dict(status="no_body_storage")
        mask_table = db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='body_quality_masks'"
        ).fetchone()
        mask_column = "q.mask" if mask_table else "NULL AS mask"
        join = (
            "LEFT JOIN body_quality_masks q ON q.observation=b.id "
            if mask_table
            else ""
        )
        policy = body_identity.policy(config)
        contract = body_observations.contract(config)
        for row in rows:
            records = db.execute(
                "SELECT b.id,b.geometry,b.rejected,m.status,m.person,"
                "CASE WHEN m.status='withheld' AND json_valid(m.proof) "
                "THEN json_extract(m.proof,'$.anonymous_fragment') END AS fragment,"
                + mask_column
                + " FROM body_observations b LEFT JOIN body_members m ON m.observation=b.id AND m.policy=? "
                + join
                + "WHERE b.scan=? AND b.contract=? AND b.cue=? ORDER BY b.id",
                (policy, head["id"], contract, row["cue"]),
            ).fetchall()
            match(row, records)
        return dict(status="compared", scan=head["id"], **_owners(rows))

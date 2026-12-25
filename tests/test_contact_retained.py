from dataclasses import replace
import json
import zlib

import numpy as np
import pytest

from stash_ai.recognition import (
    cli,
    run,
    config,
    contact_recovery,
    contact_retained as retained,
)
from stash_ai.recognition.database import FaceDatabase
from tests.test_contact_tracks import scene


def frame():
    pair = scene().pairs[0]
    return dict(
        cue=0,
        size=(96, 64),
        status="candidate",
        regions=[contact_recovery._region(r, i) for i, r in enumerate(pair.regions)],
    )


def record(oid, bounds=(0, 0, 48, 64), mask=False):
    packed = None
    if mask:
        packed = zlib.compress(np.packbits(np.ones((bounds[3] - bounds[1], bounds[2] - bounds[0]), np.uint8)).tobytes())
    return dict(
        id=oid,
        geometry=json.dumps(dict(bounds=bounds)),
        mask=packed,
        person="same",
        status="accepted",
        rejected=None,
    )


def test_ties_missing_masks_and_both_sides_of_an_owner():
    row = frame()
    retained.match(row, [record("a"), record("b")])
    assert row["regions"][0]["retained"]["result"] == "ambiguous"
    assert row["regions"][1]["retained"]["result"] == "unmatched"
    retained.match(row, [record("a"), record("c", (48, 0, 96, 64), True)])
    assert [r["retained"]["method"] for r in row["regions"]] == ["box", "mask"]
    assert retained._owners([row])["conflict"]
    retained.match(row, [record("a", (0, 0, 96, 64))])
    assert all(r["retained"]["result"] == "unmatched" for r in row["regions"])


def test_retained_snapshot_and_rejection_are_read_only(tmp_path, monkeypatch):
    from stash_ai.recognition import models, scanning, body_observations

    url = "http://localhost:9999"
    monkeypatch.setenv("STASH_URL", url)
    cfg = replace(config.load(device="cpu"), database=tmp_path / "local.db")
    ns = models.namespace(cfg)
    policy = scanning.scan_identity(cfg, ns)
    with FaceDatabase(cfg.database) as state:
        db = state.connection
        db.execute(
            "INSERT INTO scans VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (
                "x",
                run.instance_scope(url),
                "7",
                ns,
                "pixels",
                policy,
                "{}",
                "{}",
                1,
                1,
                "complete",
            ),
        )
        db.execute(
            "INSERT INTO body_observations VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (
                "body",
                "x",
                0,
                0.0,
                body_observations.contract(cfg),
                None,
                record("body")["geometry"],
                "{}",
                "rejected",
                None,
                None,
            ),
        )
        db.commit()
    row = frame()
    assert retained.link(cfg, "7", "old", [row])["status"] == "incompatible_scan"
    assert "retained" not in row["regions"][0]
    report = retained.link(cfg, "7", "pixels", [row])
    link = row["regions"][0]["retained"]
    assert link["observation"] == "body" and link["rejected"] == "rejected"
    assert report["accepted_owners"] == [[], []] and not report["conflict"]
    with FaceDatabase(cfg.database) as state:
        assert (
            state.connection.execute("SELECT COUNT(*) FROM body_members").fetchone()[0]
            == 0
        )


def test_only_follow_a_successful_single_scene_run(tmp_path, monkeypatch):
    out = str(tmp_path / "result.json")
    argv = [
        "run",
        "--scene-id",
        "7",
        "--contact-cue",
        "0",
        "--contact-cue",
        "1",
        "--contact-output",
        out,
    ]
    called = []
    monkeypatch.setattr(run, "execute", lambda *a, **kw: 1)
    monkeypatch.setattr(
        contact_recovery, "execute", lambda args, *a: called.append(args) or 0
    )
    assert cli.main(argv) == 1 and not called
    monkeypatch.setattr(run, "execute", lambda *a, **kw: 0)
    assert cli.main(argv) == 0 and len(called) == 1
    assert (
        called[0].link_retained
        and called[0].cue_index == [0, 1]
        and called[0].scene_id == "7"
    )
    for extra in [["--scene-id", "3"], ["--contact-cue", "0"], ["--profile-json", out]]:
        with pytest.raises(SystemExit):
            cli.main([*argv, *extra])
    assert len(called) == 1


def test_box_containing_most_of_other_subject_cannot_link():
    import base64

    row = frame()
    peer = np.zeros((64, 96), np.uint8)
    peer[12:27, 20:33] = 1
    row["regions"][1].update(
        bounds=[20, 12, 33, 27],
        mask=base64.b64encode(zlib.compress(np.packbits(peer).tobytes())).decode(),
    )
    retained.match(row, [record("merged")])
    result = row["regions"][0]["retained"]
    assert result["result"] == "ambiguous" and result["peer_coverage"] == 1.0
    assert "observation" not in result


def test_dominant_mask_containing_the_other_person_is_not_an_owner():
    import base64

    row = frame()
    peer = np.zeros((64, 96), np.uint8)
    peer[:, 48:60] = 1
    row["regions"][1].update(
        bounds=[48, 0, 60, 64],
        mask=base64.b64encode(zlib.compress(np.packbits(peer).tobytes())).decode(),
    )
    # 80% IoU with the large subject and a large winning margin are misleading.
    merged = record("both", (0, 0, 60, 64), True)
    retained.match(row, [merged])
    result = row["regions"][0]["retained"]
    assert result["iou"] == 0.8
    assert result["result"] == "ambiguous" and result["reason"] == "contains_peer"
    assert result["peer_coverage"] == 1 and "observation" not in result
    # The same enclosing box with a clean stored mask must still be usable.
    clean = np.zeros((64, 60), np.uint8)
    clean[:, :48] = 1
    merged["mask"] = zlib.compress(np.packbits(clean).tobytes())
    retained.match(row, [merged])
    assert row["regions"][0]["retained"]["result"] == "linked"
    row["status"] = "ambiguous"
    retained.match(row, [merged])
    assert all("retained" not in r for r in row["regions"])


def test_half_of_peer_counts_only_if_it_is_stored_foreground():
    row = frame()
    mask = np.zeros((64, 96), np.uint8)
    mask[:, :72] = 1
    entry = record("both", (0, 0, 96, 64))
    entry["mask"] = zlib.compress(np.packbits(mask).tobytes())
    retained.match(row, [entry])
    result = row["regions"][0]["retained"]
    assert result["reason"] == "contains_peer" and result["peer_coverage"] == 0.5
    mask[:, 71] = 0
    entry["mask"] = zlib.compress(np.packbits(mask).tobytes())
    retained.match(row, [entry])
    assert row["regions"][0]["retained"]["result"] == "linked"

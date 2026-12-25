import json

import pytest
from PIL import Image

from stash_ai.recognition import cli, contact_decisions, contact_recovery, contact_retained
from tests.test_contact_decisions import inputs
from tests.test_contact_retained import frame, record


def test_recheck_requires_masks_and_keeps_fragments_separate():
    row = dict(frame(), status="reviewed")
    entry = row["regions"][0]
    contact_retained.match(row, [record("box")])
    assert entry["retained"]["reason"] == "missing_stored_mask"
    assert "observation" not in entry["retained"]
    stored = dict(record("mask", mask=True), status="withheld", fragment="local")
    contact_retained.match(row, [stored])
    assert entry["retained"]["observation"] == "mask"
    assert entry["retained"]["anonymous_fragment"] == "local"
    assert contact_retained._owners([row])["accepted_owners"] == [[], []]
    row["status"] = "excluded"
    contact_retained.match(row, [stored])
    assert "retained" not in entry


@pytest.mark.parametrize("changed", ["scene", "pixels", "size", "time", "missing", None])
def test_review_compare_reopens_exact_clip(tmp_path, monkeypatch, changed):
    source, decisions = inputs()
    argv = ["contact-review", "--link-retained", "--scene-id", "13" if changed == "scene" else "12"]
    for row, edit in zip(source["frames"], decisions["decisions"]):
        i = row["cue"]
        with Image.new("RGB", (96, 64), i) as image:
            row["pixels"] = edit["pixels"] = contact_recovery.pixel_key(image)
        row["seconds"] = float(i)
    decisions["source"] = contact_decisions.fingerprint(source)
    for name, obj in (("tracks", source), ("decisions", decisions)):
        path = tmp_path / (name + ".json")
        path.write_text(json.dumps(obj))
        argv.extend(["--" + name, str(path)])
    path = tmp_path / "out.json"
    argv.extend(["--output", str(path)])
    called = []

    def images(request, cfg, services, provenance):
        assert request.scene_id == "12" and services == "fixture"
        assert request.cue_index == [0, 1, 2]
        provenance["input_sha"] = "fresh"
        for i in request.cue_index:
            if i == 2 and changed == "missing":
                return
            size = (64, 96) if i == 2 and changed == "size" else (96, 64)
            color = 4 if i == 2 and changed == "pixels" else i
            with Image.new("RGB", size, color) as image:
                yield i, float(i + (i == 2 and changed == "time")), image

    def link(cfg, scene, digest, rows):
        assert (cfg, scene, digest) == ("config", "12", "fresh")
        assert [r["status"] for r in rows] == ["reviewed", "reviewed", "excluded"]
        assert "stale" not in json.dumps(rows)
        called.append(True)
        return {"status": "compared"}

    monkeypatch.setattr(cli, "load", lambda *a, **k: "config")
    monkeypatch.setattr(contact_recovery, "_images", images)
    monkeypatch.setattr(contact_retained, "link", link)
    if changed:
        with pytest.raises(ValueError):
            cli.main(argv, services="fixture")
        assert not path.exists() and not called
    else:
        assert cli.main(argv, services="fixture") == 0
        assert called == [True] and json.loads(path.read_text())["retained"]["status"] == "compared"


@pytest.mark.parametrize("extra", [["--scene-id", "1"], ["--link-retained"], ["--faces-db", "db"]])
def test_require_explicit_comparison(extra):
    with pytest.raises(SystemExit):
        cli.main(["contact-review", "--tracks", "a", "--decisions", "b", "--output", "c", *extra])

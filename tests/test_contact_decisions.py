import json
import pytest

from stash_ai.recognition import cli
from stash_ai.recognition.contact_decisions import apply, fingerprint
from tests.test_contact_retained import frame


def inputs():
    rows = [dict(frame(), cue=i, seconds=None, pixels=str(i)*64) for i in range(3)]
    rows[1]["regions"][0]["retained"] = dict(observation="stale")
    rows[2].update(status="no_pair", regions=[])
    tracks = dict(format="contact-tracks-v1", scene="12", frames=rows)
    decisions = dict(
        format="contact-decisions-v2", scene="12", source=fingerprint(tracks),
        decisions=[dict(cue=i, pixels=str(i)*64, action=action)
                   for i, action in enumerate(("keep", "swap", "exclude"))],
    )
    return tracks, decisions


def test_private_offline_roundtrip_does_not_read_config_or_overwrite(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "load", lambda *a, **kw: pytest.fail("offline review"))
    tracks, choices = inputs()
    argv = ["contact-review"]
    for flag, data in [("tracks", tracks), ("decisions", choices), ("output", None)]:
        path = tmp_path / (flag + ".json")
        if data:
            path.write_text(json.dumps(data))
        argv.extend(["--" + flag, str(path)])
    assert cli.main(argv) == 0
    data = json.loads(path.read_text())
    a, b, gap = data["frames"]
    assert a["status"] == b["status"] == "reviewed"
    assert a["regions"][0]["bounds"] == b["regions"][1]["bounds"]
    assert b["regions"][1]["track"] == 1
    assert "stale" not in path.read_text()
    assert gap["status"] == "excluded" and gap["regions"] == []
    with pytest.raises(FileExistsError):
        cli.main(argv)


@pytest.mark.parametrize("case", ["missing", "extra", "switch", "stale", "v1", "scene", "keep_gap", "pixels"])
def test_decisions_are_bound_to_actual_mask_order_as_well_as_image(case):
    tracks, choices = inputs()
    edits = choices["decisions"]
    if case == "missing":
        edits.pop()
    elif case == "extra":
        edits.append(edits[0])
    elif case == "switch":
        edits.reverse()
    elif case == "stale":
        tracks["frames"][0]["regions"].reverse()
    elif case == "v1":
        choices["format"] = "contact-decisions-v1"
    elif case == "scene":
        choices["scene"] = "13"
    elif case == "keep_gap":
        edits[2]["action"] = "keep"
    else:
        edits[1]["pixels"] = "f"*64
    with pytest.raises(ValueError):
        apply(tracks, choices)


def test_pick_alternative_masks_once_and_reverse():
    from stash_ai.recognition.contact_recovery import _options
    from tests.test_contact_tracks import scene

    tracks, choices = inputs()
    row = tracks["frames"][0]
    row["options"] = _options(scene())
    assert len(row["options"]["proposals"]) == 2
    choices["source"] = fingerprint(tracks)
    edit = choices["decisions"][0]
    edit.update(action="select", pair=1, reverse=True)
    view = apply(tracks, choices)["frames"][0]
    assert view["selected_pair"] == 1 and view["reversed"]
    assert view["regions"][0]["bounds"] == row["regions"][1]["bounds"]
    for invalid in [0, -1, 2, True]:
        edit["pair"] = invalid
        with pytest.raises(ValueError):
            apply(tracks, choices)


def test_user_outlines_can_repair_a_missing_pair_with_explicit_provenance():
    from stash_ai.recognition.contact_retained import _mask

    tracks, choices = inputs()
    first = [[1, 2], [40, 2], [40, 30], [1, 30]]
    second = [[51, 2], [92, 3], [60, 53]]
    edit = choices["decisions"][2]
    edit.update(action="outline", polygons=[first, second])
    view = apply(tracks, choices)["frames"][2]
    assert view["original_status"] == "no_pair" and view["status"] == "reviewed"
    a, b = view["regions"]
    assert a["view"] == "manual" and a["score"] is None
    assert a["bounds"] == (1, 2, 41, 31)
    assert _mask(a, view["size"])[23, 18]
    assert not _mask(b, view["size"])[23, 18]
    for invalid in [first, second[:2], second + [[96, 20]], [[0, 0]] * 3, second * 180]:
        edit["polygons"] = [first, invalid]
        with pytest.raises(ValueError):
            apply(tracks, choices)


def test_duplicate_is_never_a_second_witness():
    tracks, choices = inputs()
    tracks["frames"][2]["status"] = "duplicate"
    choices["source"] = fingerprint(tracks)
    choices["decisions"][2]["action"] = "outline"
    with pytest.raises(ValueError, match="duplicate"):
        apply(tracks, choices)

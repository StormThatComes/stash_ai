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

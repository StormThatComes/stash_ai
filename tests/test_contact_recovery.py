from contextlib import contextmanager
import json
from types import SimpleNamespace
import pytest
from PIL import Image
from stash_ai.recognition import cli, contact_recovery as recovery
from tests.test_contact_tracks import scene


class Stub:
    def __init__(self, config, *, single):
        self.count = 0

    def prepare(self, image):
        self.count += 1
        return None if self.count == 3 else scene(self.count == 2)


def test_cli_local_clip_no_raw_paths_or_embeddings(tmp_path, monkeypatch):
    monkeypatch.setattr(recovery, "Engine", Stub)
    paths = []
    for i in [3, 2, 2, 0]:
        p = tmp_path / f"private-name-{len(paths)}.png"
        with Image.new("RGB", (96, 64), (i, 0, 0)) as im:
            im.save(p)
        paths += ["--frame", str(p)]
    out = tmp_path / "new.json"
    argv = ["contact-recover", *paths, "--device", "cpu", "--output", str(out)]
    assert cli.main(argv) == 0
    raw = out.read_text()
    assert "private-name" not in raw and "embedding" not in raw
    content = json.loads(raw)
    a, b, repeat, gap = content["frames"]
    assert a["regions"][0]["track"] == 0 and b["regions"][1]["track"] == 1
    assert a["regions"][0]["bounds"] == b["regions"][1]["bounds"]
    assert repeat["status"] == "duplicate" and gap["status"] == "no_pair"
    assert not gap["regions"]
    with pytest.raises(FileExistsError):
        cli.main(argv)


def test_vtt_indices_and_source_lifetime(tmp_path, monkeypatch):
    from stash_ai.recognition import detection_session as session

    monkeypatch.setattr(recovery, "Engine", Stub)
    done = []

    @contextmanager
    def open_scene(services, config, scene_id):
        assert scene_id == "7"
        yield object()
        done.append(True)

    def read(source, sid, index):
        return session.CueFrame(
            sid,
            index,
            SimpleNamespace(start=index * 0.5),
            Image.new("RGB", (96, 64), (index, 0, 0)),
        )

    monkeypatch.setattr(session, "open_scene", open_scene)
    monkeypatch.setattr(session, "read_cue", read)
    out = tmp_path / "new.json"
    args = [
        "contact-recover",
        "--scene-id",
        "7",
        "--output",
        str(out),
        "--single-model",
    ]
    with pytest.raises(ValueError):
        cli.main([*args, "--cue-index", "1", "--cue-index", "1"])
    assert (
        cli.main([*args, "--cue-index", "8", "--cue-index", "2"], services=object())
        == 0
    )
    data = json.loads(out.read_text())
    assert done and data["scene"] == "7" and len(data["models"]) == 1
    assert [(f["cue"], f["seconds"]) for f in data["frames"]] == [(8, 4.0), (2, 1.0)]


def test_encoder_hook_removed_on_failure(monkeypatch):
    pytest.importorskip("torch")
    engine = recovery.Engine.__new__(recovery.Engine)
    done = []
    handle = SimpleNamespace(remove=lambda: done.append(True))
    encoder = SimpleNamespace(register_forward_hook=lambda fn: handle)
    engine.primary = SimpleNamespace(
        model=SimpleNamespace(backbone=[SimpleNamespace(encoder=encoder)])
    )

    def fail(*a):
        raise RuntimeError("model failed")

    monkeypatch.setattr(recovery.proposals, "from_segmenter", fail)
    with pytest.raises(RuntimeError, match="model failed"):
        engine.prepare(None)
    assert done


def test_offline_review_requires_opt_in_and_separate_file(tmp_path, monkeypatch):
    from stash_ai.recognition.contact_clip_review import render, warnings

    monkeypatch.setattr(recovery, "Engine", Stub)
    a, b = tmp_path / "a.png", tmp_path / "b.png"
    with Image.new("RGB", (96, 64), "red") as im:
        im.save(a)
    with Image.new("RGB", (96, 64), "blue") as im:
        im.save(b)
    out, page = tmp_path / "tracks.json", tmp_path / "review.html"
    argv = [
        "contact-recover",
        "--frame",
        str(a),
        "--frame",
        str(b),
        "--output",
        str(out),
        "--review-html",
    ]
    with pytest.raises(ValueError):
        cli.main(argv + [str(out)])
    assert not out.exists()
    assert cli.main(argv + [str(page)]) == 0
    data = json.loads(out.read_text())
    assert data["review"] == ["short_context"]
    assert "data:image/jpeg;base64," in page.read_text()
    assert "data:image/jpeg;base64," not in out.read_text()
    data["retained"] = dict(conflict=True, example="</script><img>")
    data["frames"][0]["margin"] = 0.001
    assert "owner_conflict" in warnings(data) and "small_margin" in warnings(data)
    assert "</script><img>" not in render(data, ["a", "b"])
    with pytest.raises(ValueError):
        render(data, [])

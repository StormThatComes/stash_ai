from dataclasses import replace
import json
import pytest
from stash_ai.recognition import contact_corroboration as review


def row(uid, cue):
    return dict(
        id=uid,
        scan="scene",
        cue=cue,
        quality=json.dumps(dict(quality=dict(pixel_digest=uid))),
    )


def view(v, **kwargs):
    return review.Views(v, lambda: v, "geometry", "mask", 0.9, **kwargs)


def fixture():
    rows = [row("a", 1), row("r", 1), row("b", 2), row("s", 2)]
    data = {r["id"]: view([1, 0] if r["id"] in "ab" else [0, 1]) for r in rows}
    return rows, data


def test_mutual_margin_requires_two_measured_rivals_and_both_views():
    rows, data = fixture()
    a, r, b, s = rows
    with review.capture(data.get, "model") as audit:

        def score(peers=rows):
            return audit.pair(a, b, peers, data, 0.36)

        assert score()["passes"]
        assert score()["masked"]["reverse"]["rival"] == "r"
        assert audit.calls == 4
        assert score([a, b, r])["reason"] == "missing_rival"
        assert score([a, b, s])["reason"] == "missing_rival"
        data["s"] = replace(data["s"], masked=lambda: [1, 0], mask_digest="changed")
        assert score()["reason"] == "rival_margin"
        assert audit.calls == 5
        data["s"] = replace(data["s"], masked=None)
        assert score()["masked"]["forward"]["source"] == "rgb_no_mask"
        data["s"] = None
        assert score()["reason"] == "unmeasured_rival"
    assert not audit.cache and not review.active()


def test_missing_or_unresolved_owner_and_same_frame_veto_even_perfect_vectors():
    rows, data = fixture()
    a, r, b, s = rows
    audit = review.Audit(None, "model")
    assert audit.pair(a, r, rows, data, 0.36)["reason"] == "copresent"
    for changes in (
        dict(owner_resolved=False),
        dict(detector_score=0.5),
        dict(masked=None),
        dict(mask_digest=""),
    ):
        data["b"] = replace(data["a"], **changes)
        assert not audit.pair(a, b, rows, data, 0.36)["passes"]


def test_weakest_independent_edge_veto_and_different_face_gates(monkeypatch):
    from stash_ai.recognition import person_anchor

    monkeypatch.setattr(person_anchor, "body_gate", lambda *a: dict(eligible=True))
    rows, data = fixture()
    rows.extend([row("c", 3), row("t", 3)])
    data.update(c=view([1, 0]), t=view([0, 1]))
    for k in "abc":
        f = review.Face([1, 0], True, 3, True, 0.9)
        data[k].faces.update(one=f, two=replace(f, accepted=False))
    audit = review.Audit(lambda r: data[r["id"]], "model")

    def vote():
        return audit.evaluate(
            rows[::2],
            rows,
            dict(min_support=2, match_threshold=0.36),
            lambda rs, s: rs,
            lambda *a: False,
        )

    result = vote()
    assert result["geometry_two"] and result["face_one"] and not result["face_two"]
    data["a"] = view([0.8, -0.6])
    data["c"] = view([0.8, 0.6])
    for k in "rst":
        data[k] = view([-1, 0])
    result = vote()
    assert len(result["pairs"]) == 3 and sum(p["passes"] for p in result["pairs"]) == 2
    assert not result["dual"]
    rows[0]["face_person"] = "first"
    rows[2]["face_person"] = "other"
    assert vote()["reason"] == "different_owners"


def test_invalid_vectors_never_count_and_failed_context_restores_caller():
    assert review.cosine([0, 0], [1, 0]) is None
    assert review.cosine([float("nan")], [1]) is None
    with pytest.raises(RuntimeError), review.capture(None, "model"):
        raise RuntimeError
    assert not review.active()


def test_audit_forces_coordinator_on_cold_replay_and_emits_no_decisions(monkeypatch):
    from stash_ai.recognition import body_identity, body_scene_jobs

    sentinel = object()
    monkeypatch.setattr(
        body_identity, "scene_plan", lambda db, scan, config: (scan, [], {})
    )
    with review.capture(None, "model") as audit:
        plans = list(
            body_scene_jobs.planned(
                sentinel, [{"scan": "test"}], sentinel, ids_only=True
            )
        )
        assert plans == [("test", [], {})] and audit.records == []


def test_disputed_or_unmeasured_face_support_cannot_vote_after_quality(monkeypatch):
    import numpy as np
    from types import SimpleNamespace
    from stash_ai.recognition import body_overlap, sapiensid_backend

    mask = np.ones((20, 20), dtype=bool)
    person = dict(
        bounds=[0, 0, 20, 20],
        keypoints=[[-1, -1]] * 17,
        score=0.91,
        pose_refinement=dict(overlap_mask="mask"),
    )
    monkeypatch.setattr(body_overlap, "foreground_mask", lambda p: (mask, 400))
    monkeypatch.setattr(
        sapiensid_backend, "associate", lambda fs, *args: [0 for f in fs]
    )
    face = SimpleNamespace(score=0.98, landmarks=[[2, 2]] * 5)
    unknown = face, [1, 0], {}
    weak = SimpleNamespace(score=0.5), [1, 0], dict(rejected=None)
    other = face, [1, 0], dict(rejected=None, disputed=True)
    views = review.frame_views(
        [person],
        [[1, 0]],
        lambda i, p: [1, 0],
        dict(
            first=[unknown], second=[other], duplicate=[unknown, unknown], weak=[weak]
        ),
        0.3,
    )
    faces = views[0].faces
    assert not faces["first"].accepted and not faces["second"].usable()
    assert not faces["duplicate"].usable() and "weak" not in faces

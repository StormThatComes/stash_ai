from itertools import product
import pytest
from benchmarks import recognition_contact_validation as validation
from benchmarks.recognition_contact_geometry import context, match


def scene(name, source, cast=()):
    return dict(
        id=name,
        source=source,
        cast_ids=cast,
        frames=[dict(id=name + str(i)) for i in range(4)],
    )


def test_absences_background_and_copresence_are_distinct():
    scenes = [scene("a", "1"), scene("b", "2")]
    report = validation.score(
        scenes, dict(a0A="g", a1A="g", a0B="g", a3B="h", other="g", peer="g")
    )
    assert (
        report["possible"],
        report["same_frame_negatives"],
        report["cross_frame_negatives"],
    ) == (24, 8, 24)
    assert (
        report["tp"],
        report["fp"],
        report["missing"],
        report["fragmented"],
        report["mixed"],
    ) == (1, 2, 2, 1, 1)
    assert len(report["copresent"]) == len(report["cross_errors"]) == 1
    assert (report["links_to_unlabelled"], report["unlabelled_pairs"]) == (6, 1)
    empty = validation.score(scenes, {})
    assert empty["missing"] == 4 and empty["lost"] == 24 and empty["coverage"] == 0


def test_training_never_sees_related_recordings_and_keeps_zero_folds():
    scenes = [
        scene("a", "s1", ["x"]),
        scene("b", "s2", ["x", "y"]),
        scene("c", "s3", ["y"]),
        scene("d", "s4"),
    ]
    trials = {
        v + str(t): dict(good=[], bad=[], unlabelled=[])
        for v, t in product(
            ["raw", "mask", "avg", "both"], [0.32, 0.360113, 0.4, 0.42, 0.46, 0.5]
        )
    }
    trials["raw0.42"]["good"] = ["a0A~a1A"]
    folds = validation.folds(scenes, trials)
    assert len(folds) == 2
    assert folds[0]["hold"] == ["s1", "s2", "s3"] and folds[0]["selected"] != "raw0.42"
    assert all(
        not set(r["hold"]) & set(r["train"])
        and r["tp"] == 0
        and r["missed"] == r["possible"]
        for r in folds
    )
    trials["raw0.42"]["good"] = ["a0A~d1A"]
    with pytest.raises(ValueError):
        validation.folds(scenes, trials)


def test_exact_membership_comparison_ignores_only_group_names():
    scenes = [scene("a", "one")]
    cases = {
        "cold": dict(members=dict(a0A="g", a1A="g")),
        "same": dict(members=dict(a0A="h", a1A="h")),
        "changed": dict(members=dict(a1A="g", a3A="g")),
    }
    assert validation.compare_orders(cases, ["cold", "same"], scenes)["stable"]
    report = validation.compare_orders(cases, [*cases, "absent"], scenes)
    assert report["different"] == ["changed"] and report["missing"] == ["absent"]
    first = validation.config(cases["cold"], "cold")["policy_id"]
    assert first == validation.config(dict(alt=4), "same")["policy_id"]
    for switch in (
        dict(gated_face=True),
        dict(detector="face"),
        dict(options=dict(defer_contact_births=False)),
        dict(vector="sep"),
        dict(options=dict(anchor_keypoint_rules={})),
        dict(body_view="dual"),
    ):
        assert first != validation.config(switch, "new")["policy_id"]


def test_shared_box_never_counts_twice_and_reports_alternative():
    f = dict(id="frame", width=100, height=100, A=[20, 40], B=[48, 45])
    result = match(f, [0, 0, 60, 100, 10, 5, 80, 100], [[0, 0, 85, 100]], 0.5)
    assert (
        result["matched"] == 1
        and result["contested"]
        and result["alternative"] is not None
    )
    assert result["primary"] != result["alternative"]
    assert match(f, [0, 0, 60, 100, 10, 5, 80, 100], [], 0.3)["matched"] == 0


def test_pre_and_post_contact_controls_are_separate():
    window = context(dict(scene("a", "s"), control=True), 3, 5)
    assert (
        window["control"] and window["before"] == [1, 3] and window["after"] == [5, 7]
    )
    with pytest.raises(ValueError):
        context(scene("a", "s"), 4, 3)


def test_video_context_requires_three_intervals_and_uses_absolute_time(
    monkeypatch, tmp_path
):
    from benchmarks import recognition_contact_geometry as geo
    from types import SimpleNamespace

    lines = ["#tb 0: 1/1000", "0,0,0,1,7,a", "0,0,2000,1,7,b", "0,0,4000,1,7,c"]

    def fake(cmd, **options):
        assert cmd[cmd.index("-seek_timestamp") + 1] == "1" and "-an" in cmd
        assert cmd[cmd.index("-ss") + 1] == "398"
        return SimpleNamespace(stdout="\n".join(lines))

    monkeypatch.setattr(geo.subprocess, "run", fake)
    window = context(scene("a", "s"), 400, 402)
    frames = geo.decode_window(tmp_path / "clip", window)
    assert [r["region"] for r in frames] == ["before", "contact", "after"]
    lines.pop()
    with pytest.raises(ValueError):
        geo.decode_window(tmp_path / "clip", window)

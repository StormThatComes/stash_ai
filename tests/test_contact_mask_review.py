import json
import sqlite3

import numpy as np
import pytest

from stash_ai.recognition import (
    body_diagnostics as diag,
    body_overlap,
    contact_measurements,
    kim_blur,
)


def test_filter_requires_recorded_exclusive_failure():
    db = sqlite3.connect(":memory:")
    diag.register(db)
    for gates, expected in (
        (None, (0, 0)),
        ([diag.KIM], (1, 0)),
        ([diag.KIM, diag.POINTS_FAILURE], (0, 1)),
    ):
        q = dict(
            quality=dict(
                collection_failures=gates, kim_blur=dict(status="mask_unavailable")
            )
        )
        result = []
        for field in ("kim_only", "kim_with_other_gates"):
            sql = (
                "SELECT "
                + diag.filter_sql(field)
                + " FROM (SELECT ? AS rejected,? AS quality) o"
            )
            result.append(
                db.execute(sql, (field, diag.KIM, json.dumps(q))).fetchone()[0]
            )
        assert tuple(result) == expected
        outcome = diag.diagnosis(
            diag.KIM,
            q["quality"],
            dict(pose_refinement=dict(reason="no_match")),
            linked=False,
        )
        assert outcome["mask_reason"] == "no_match"
        assert outcome.get("blockers") == gates
    db.close()


def test_zero_overlap_does_not_confirm_isolation_or_change_assignment():
    p = dict(
        bounds=[0, 0, 20, 20],
        keypoints=[[15, 12]] + [[-1, -1]] * 16,
        pose_refinement=dict(mask_valid=True, separated=True),
    )
    other = dict(p, keypoints=[[1, 1], [4, 2]] + [[-1, -1]] * 15)
    a = np.zeros((20, 20), bool)
    a[:, :10] = True
    m = {id(p): (a, 200), id(other): (~a, 200)}
    q = body_overlap.measure(p, [p, other], masks=m, audit=True)
    assert q["mask_overlap_peak"] == 0 and q["unverified_box_peak"] is None
    d = contact_measurements.describe(p, [p, other], m, q, {}, False)
    assert d["peer_only_joints"] == [0] and "extra_head" in d["signals"]
    assert d["separation"] == "unconfirmed" and not d["role_changed"]
    m[id(other)] = None
    assert (
        body_overlap.measure(p, [p, other], masks=m, audit=True)["unverified_box_peak"]
        == 1.0
    )
    d = contact_measurements.describe(p, [p], m, dict(frame_size=[22, 22]), {}, False)
    assert d["priority"] == "review" and d["partner_data"] == "no_partner_data"
    assert p["keypoints"][0] == [15, 12]


def test_empty_region_is_not_an_estimator_exception(monkeypatch):
    from stash_ai.recognition import profiling

    counts = []
    monkeypatch.setattr(profiling, "pipeline_count", counts.append)
    model = kim_blur.Estimator(None)
    q = kim_blur.unavailable("empty_region")
    assert model.measure_many([q]) == [q]
    model.device = "cpu"

    def fail(_):
        raise RuntimeError("failed")

    monkeypatch.setattr(model, "_calculate", fail)
    with pytest.raises(RuntimeError, match="failed"):
        model.measure_many([("input",)])
    assert counts == ["kim_empty_region", "kim_estimator_exception"]


def test_kim_retry_counts_collection_and_final_pairs_independently():
    from benchmarks.recognition_contact_ab import compare_runs

    row = dict(
        scene="s",
        cue=1,
        kim_limits={},
        owner=None,
        rejected="person_kim_blur_unavailable",
    )
    result = compare_runs({"crop": row}, {"crop": dict(row, rejected=None)})
    assert result["outcomes"]["collected"]["gained"] == ["crop"]
    assert result["outcomes"]["pairs"]["gained"] == []
    assert "owner" not in result["subjects"][0]["a"]


def test_unmeasured_partner_overlap_gets_review_priority_without_becoming_proof():
    p = dict(
        bounds=[0, 0, 20, 20],
        keypoints=[[-1, -1]] * 17,
        pose_refinement=dict(mask_valid=True),
    )
    peer = dict(p, bounds=[10, 1, 21, 19])
    data = {id(p): (np.ones((20, 20), bool), 400), id(peer): None}
    quality = body_overlap.measure(p, [p, peer], masks=data, audit=True)
    report = contact_measurements.describe(p, [p, peer], data, quality, {}, False)
    assert report["priority"] == "review" and report["unresolved_peer_overlap"]
    assert report["risk"] == "unknown" and not report["signals"]
    assert report["review_before_promotion"] and not report["role_changed"]
    quality["unverified_box_peak"] = 0.24
    assert (
        contact_measurements.describe(p, [p, peer], data, quality, {}, False)[
            "priority"
        ]
        == "normal"
    )

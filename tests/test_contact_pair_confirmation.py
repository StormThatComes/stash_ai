import json
import numpy as np
import pytest

from stash_ai.recognition import person_anchor
from stash_ai.recognition.body_probe import resolve
from stash_ai.recognition.contact_pair_confirmation import Confirmation, retained_views


def scene():
    rows = []
    for cue in [0, 1]:
        records = []
        for i, v in enumerate(np.eye(2, 4096, dtype=np.float32)):
            oid = str(2 * cue + i)
            source, alternate = (
                ("full", "validated_mask") if cue == 0 else ("masked", "full")
            )
            probe = dict(
                mode="paired_contact",
                mask_digest=oid,
                source=source,
                alternate=alternate,
            )
            meta = dict(
                _probe=v,
                _body={},
                quality=dict(
                    pixel_digest=oid,
                    embedding_foreground=source,
                    foreground_probe=probe,
                ),
                person=dict(score=0.91, pose_refinement=dict(mask_valid=True)),
            )
            records.append((oid, meta, v, None))
        resolve(records)
        for oid, meta, v, _ in records:
            rows.append(
                dict(
                    id=oid,
                    scan="x",
                    cue=cue,
                    _vector=v,
                    _paired_input=meta.pop("_paired_input"),
                    quality=json.dumps(meta),
                )
            )
    return rows


@pytest.fixture
def check(monkeypatch):
    monkeypatch.setattr(person_anchor, "body_gate", lambda *a: dict(eligible=True))

    def run(rows, voters=lambda group, s: group, **opts):
        config = dict(min_support=2, match_threshold=0.4, **opts)
        return Confirmation(rows, config).check(rows[::2], voters, lambda *a: False)

    return run


def test_confirm_both_input_orders_without_leaking_vectors(check):
    rows = scene()
    result = check(rows)
    assert result["confirmed"] and result["pairs"] == 1
    assert result["weakest"]["masked"]["forward"]["rival"] == "3"
    assert len(json.dumps(result)) < 2000
    assert check(rows[:3])["reason"] == "missing_rival"
    assert check(rows, lambda group, s: group[:1])["reason"] == "dependent_samples"
    assert check(rows, contact_max_cues=1)["reason"] == "window_limit"
    rows[0]["face_person"] = "p"
    rows[2]["face_person"] = "q"
    assert check(rows)["reason"] == "different_owners"


def test_reject_stale_unknown_or_conflicting_alternates(check):
    rows = scene()
    other = rows[3]
    other["_owner_probe"] = other.pop("_paired_input")
    assert check(rows)["reason"] == "unmeasured_rival"
    other["_paired_input"] = rows[0]["_paired_input"]
    assert check(rows)["reason"] == "rival_margin"
    rows[0]["quality"] = rows[0]["quality"].replace(
        "validated_mask", "unshared_interior"
    )
    assert retained_views(rows[0]) is None
    rows[2]["geometry"] = dict(pose_refinement=dict(mask_conflict=True))
    assert retained_views(rows[2]) is None


def test_prepare_queues_extra_rgb_or_mask_only_in_contact():
    pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    from PIL import Image
    from base64 import b64encode
    from stash_ai.recognition.body_probe import prepare
    from stash_ai.recognition.encoder_resize import BodyResize

    region = np.ones((80, 80), bool)
    packed = b64encode(np.packbits(region).tobytes()).decode("ascii")
    p = dict(bounds=[0, 0, 80, 80], pose_refinement=dict(overlap_mask=packed))
    with Image.new("RGB", (80, 80)) as im:
        for first, expected in [("full", "validated_mask"), ("masked", "full")]:
            meta = dict(quality=dict(embedding_foreground=first))

            def submit(people):
                prepare(
                    "paired_contact",
                    None,
                    im,
                    (p["bounds"], [[30, 30]] * 22),
                    p,
                    people,
                    {id(p): (region, 6400)},
                    meta,
                    BodyResize(),
                    queue=lambda value: 7,
                )

            submit([p])
            assert "_pending_probe" not in meta
            submit([p, {}])
            assert meta["_pending_probe"] == 7
            assert meta["quality"]["foreground_probe"]["alternate"] == expected


def test_contact_scores_count_both_domains_and_rivals(check):
    from stash_ai.recognition.paired_consumers import comparisons, observe, report

    rows = scene()
    decisions = {r["id"]: {} for r in rows}
    with comparisons(6) as budget, observe() as usage:
        assert check(rows)["confirmed"]
        report(rows, decisions, usage)
    # One symmetric comparison and two directed rivals, on each input.
    assert budget == {"audit": 0, "decision": 6}
    assert [v["paired_use"] for v in decisions.values()] == [
        "both", "reference", "both", "reference"
    ]


def test_rejected_contact_scores_count_only_actual_work(check):
    from stash_ai.recognition.paired_consumers import comparisons

    rows = scene()
    rows[2]["_vector"] = rows[1]["_vector"]
    # The second cue has a masked primary, so the veto is after RGB.
    with comparisons(4) as budget:
        assert check(rows)["reason"] == "below_floor_or_unmeasured"
        assert budget == {"audit": 0, "decision": 4}
        assert check(rows, contact_max_cues=1)["reason"] == "window_limit"
        assert budget["decision"] == 4


def test_contact_cannot_skip_or_overdraw_the_last_rival(check):
    from stash_ai.recognition.paired_consumers import comparisons
    from stash_ai.recognition.resource_errors import ResourceLimit

    with comparisons(5) as budget:
        with pytest.raises(ResourceLimit, match="max_witness_comparisons"):
            check(scene())
        assert budget == {"audit": 0, "decision": 5}


def test_diagnostic_exhaustion_cannot_confirm_or_charge_decision_work(check):
    from stash_ai.recognition.paired_consumers import comparisons, diagnostics

    with comparisons(6) as budget:
        with diagnostics():
            assert check(scene())["confirmed"]
            assert check(scene())["reason"] == "comparison_limit"
        assert check(scene())["confirmed"]
        assert budget == {"audit": 6, "decision": 6}

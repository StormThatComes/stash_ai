import copy
import json

import pytest

from stash_ai.recognition.contact_pair_confirmation import Confirmation
from stash_ai.recognition.paired_fragments import preserve
from tests.test_contact_pair_confirmation import scene


def clip():
    rows = scene()
    rows.extend(copy.deepcopy(rows[:2]))
    for i, row in enumerate(rows):
        row.update(cue=i // 2, id=str(i))
        data = json.loads(row["quality"])
        data["quality"].update(width=120, height=200, pixel_digest=str(i),
                               source_cue=i // 2, transition_verified=i >= 2)
        row["quality"] = json.dumps(data)
    return rows


def replay(rows, cuts=(), independent=lambda g, s: g, **changes):
    settings = dict(match_threshold=0.4, cohesion_threshold=0.35, min_support=2)
    decisions = {
        row["id"]: dict(
            reason="body_anchor_keypoint_rules",
            status="withheld",
            track_blocker=dict(reason="no_face_root"),
            person=None,
        )
        for row in rows
    }
    decisions["0"].update(changes)
    preserve(Confirmation(rows, settings), decisions, independent, cuts)
    return decisions


def test_complete_anonymous_groups_are_order_independent_and_not_references():
    rows = clip()
    decisions = replay(rows)
    assert decisions == replay(rows[::-1])
    fragments = [d["anonymous_fragment"] for d in decisions.values()]
    assert fragments == fragments[:2] * 3 and fragments[0] != fragments[1]
    for d in decisions.values():
        assert d["status"] == "withheld" and d["person"] is None
        assert d["paired_fragment"]["pairs"] == 3
        assert d["reason"] == "body_anchor_keypoint_rules"
    assert "_vector" not in json.dumps(decisions)


@pytest.mark.parametrize("reason", ["cut", "repeat", "missing", "gap", "query", "uncertain", "face"])
def test_any_unverified_endpoint_breaks_the_chain(reason):
    rows = clip()
    options = {}
    if reason == "cut":
        options["cuts"] = [2]
    if reason == "repeat":
        options["independent"] = lambda group, s: group[:2]
    if reason == "missing":
        rows[1].pop("_paired_input")
    if reason == "gap":
        for row in rows[-2:]:
            row["cue"] = 3
    if reason == "query":
        data = json.loads(rows[0]["quality"])
        data["quality"]["query_only"] = True
        rows[0]["quality"] = json.dumps(data)
    if reason == "uncertain":
        options["track_blocker"] = dict(reason="competing_transition")
    if reason == "face":
        rows[0]["face"] = "linked"
    result = replay(rows, **options)
    assert all("anonymous_fragment" not in result[i] for i in ("0", "2", "4"))


def test_endpoints_must_agree_even_when_both_adjacent_edges_pass(monkeypatch):
    from stash_ai.recognition.contact_corroboration import Audit

    original = Audit.pair

    def compare(self, a, b, *args):
        return dict(passes=False) if abs(a["cue"] - b["cue"]) == 2 else original(self, a, b, *args)

    monkeypatch.setattr(Audit, "pair", compare)
    assert all("anonymous_fragment" not in d for d in replay(clip()).values())


def test_anonymous_fragment_edges_share_the_scene_comparison_limit():
    from stash_ai.recognition.paired_consumers import comparisons
    from stash_ai.recognition.resource_errors import ResourceLimit

    with comparisons(1) as budget:
        with pytest.raises(ResourceLimit, match="max_witness_comparisons"):
            replay(clip())
        assert budget == {"audit": 0, "decision": 1}

@pytest.mark.parametrize("change", [
    {"source_gap": True}, {"source_cue": 4}, {"view_shot": 2},
    {"transition_verified": False}, {"contact_review": {"signals": ["extra_head"]}},
])
def test_a_stored_contact_break_blocks_only_the_affected_fragment(change):
    rows = clip()
    data = json.loads(rows[2]["quality"])
    data["quality"].update(change)
    rows[2]["quality"] = json.dumps(data)
    result = replay(rows)
    assert all("anonymous_fragment" not in result[i] for i in ("0", "2", "4"))
    assert all("anonymous_fragment" in result[i] for i in ("1", "3", "5"))

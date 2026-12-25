from types import SimpleNamespace
import numpy as np
from stash_ai.recognition.rf_mask_lifecycle import retained_cores, trace


def test_foreign_head_or_torso_is_a_loss_even_when_the_union_improves():
    xy = np.full((17, 2), -1, dtype=float)
    xy[[0, 5, 11]] = [[1, 1], [2, 2], [3, 3]]
    a = SimpleNamespace(mask=np.eye(5, dtype=bool))
    b = SimpleNamespace(mask=np.fliplr(np.eye(5, dtype=bool)))
    assert not retained_cores({0: a}, {0: a, 1: b}, {})
    assert retained_cores({0: a}, {0: a, 1: b}, {0: xy}) == [dict(owner=0, joints=[5])]
    assert not retained_cores({0: a, 1: b}, {0: a, 1: b}, {0: xy})


def test_lifecycle_distinguishes_unmeasured_from_weak_and_keeps_query_zero():
    pose = dict(
        query=0,
        margin=0.13,
        initial_assignment=dict(query=0, score=0.78),
        second_instance=dict(query=1, score=0.6, accepted=False),
    )
    result = trace(dict(rf_pose=pose, reason="weak_recovery_mask"), None, None)
    assert result["proposal"] == 0 and result["assignment_margin"] == 0.13
    assert (
        result["initial_assignment"]["score"] == 0.78
        and not result["second_instance"]["accepted"]
    )
    assert result["retry_route"] == "verify_alternative"
    assert (
        trace(dict(rf_pose={}, reason="no_reliable_prompts"), None, None)["retry_route"]
        == "independent_pose_required"
    )


def test_undivided_instances_do_not_count_as_success():
    from benchmarks.recognition_mask_gates import proposals

    m = [
        dict(s=0.8, id=1, point=[True, True]),
        dict(s=0.5, id=2, point=[True, False]),
        dict(s=0.37, id=3, point=[False, True]),
    ]
    rows = [dict(f="frame", m=m)]
    hits, n, complete = proposals(rows, 0.45)
    assert n == 2 and hits["frameA"][0]["query"] == 2 and not complete
    assert proposals(rows, 0.35)[2] == {"frame"}


def test_alternate_instance_cannot_steal_a_peer(monkeypatch):
    from stash_ai.recognition import rf_workflow, rf_instances
    from stash_ai.recognition.rf_mask_lifecycle import alternative

    monkeypatch.setattr(rf_workflow, "isolated_mask_policy", lambda config: True)
    monkeypatch.setattr(
        rf_instances, "match", lambda boxes, pool, settings: ({0: pool[0]}, [0.1])
    )
    a = np.zeros((20, 20), dtype=bool)
    a[:10] = True
    original, peer, other = [
        rf_instances.Proposal(i, m, 0.8) for i, m in enumerate([a, ~a, a.copy()])
    ]
    state = SimpleNamespace(
        bounds=[0, 1],
        workflow=None,
        settings=dict(min_mask_score=0.45),
        matches={0: original, 1: peer},
        pool=[original, peer, other],
        trace=[{}, {}],
    )
    pos = np.array([[1, 1], [2, 2]])
    assert alternative(state, 0, original, pos, {}) is other
    other.mask[15, 5] = True
    assert alternative(state, 0, original, pos, {}) is None

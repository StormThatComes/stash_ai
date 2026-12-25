import pytest
from stash_ai.recognition.rf_retry_review import compare, shortlist


def test_local_pool_is_bounded_even_with_bystanders():
    strong = [[0, 0, 500, 700], [750, 300, 900, 450]]
    weak = [
        (strong[0], 0.49),
        ([300, 100, 650, 600], 0.48),
        ([301, 101, 651, 601], 0.47),
        ([5, 5, 45, 65], 0.49),
        ([700, 0, 1000, 600], 0.44),
        ([60, 0, 400, 400], 0.4),
    ]
    assert shortlist((1000, 800), strong, weak) == [1, 4]
    assert shortlist((1000, 800), strong[:1], weak[4:5]) == []


def test_strict_trial_keeps_all_owners_and_reports_joint_deltas():
    prior = dict(
        bounds=[1, 2, 3, 4],
        score=0.9,
        separated=True,
        admission=True,
        anchor=True,
        clean=True,
        mask=True,
        joints=7,
    )
    extra = dict(prior, bounds=[0, 1, 3, 4], score=0.45, anchor=False, clean=False)
    result = compare([prior], [extra, dict(prior, joints=3)])
    assert result["soft"] and not result["strict"]
    assert result["owners"][0]["delta"] == -4
    for criterion in ("mask", "admission", "anchor", "clean"):
        report = compare([prior], [dict(prior, **{criterion: False}), extra])
        assert report["losses"][criterion] and not report["soft"]
    assert not compare([prior], [extra])["strict"]
    assert not compare([prior], [prior, dict(extra, separated=False)])["soft"]
    with pytest.raises(ValueError):
        compare([prior], [prior, prior])

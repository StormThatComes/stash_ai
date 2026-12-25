import numpy as np
from stash_ai.recognition.contact_proposals import Pair, regions
from stash_ai.recognition.contact_tracks import Frame, assign


def view(split=True):
    a, b, spectator = np.zeros((3, 64, 96), np.uint8)
    a[6:58, 12:45] = 1
    b[6:58, 45:78] = 1
    spectator[1:12, 81:90] = 1
    masks = [a | b, spectator, a, b]
    x, y, left, right = regions("source", [(i, 0.8, m) for i, m in enumerate(masks)])
    pairs = [Pair((x, y), 1.0, 0)]
    if split:
        pairs.append(Pair((left, right), 0.25, 0))
    return Frame(tuple(pairs), np.array([[1., 0.], [0., 1.]])[:len(pairs)])


def test_two_consistent_splits_keep_original_ranks_and_a_gap():
    a, b, gap = assign([view(), view(), view(False)])
    assert a.imbalance_retry and b.imbalance_retry
    assert a.rank == b.rank == 2 and a.status == b.status == "candidate"
    assert a.ordered[0].instance == 2
    assert gap.imbalance_retry and gap.status == "ambiguous"


def test_repeated_tiny_bystander_without_two_splits_is_ambiguous():
    for result in assign([view(), view(False), None]):
        if result is not None:
            assert result.status == "ambiguous" and result.imbalance_retry
    assert assign([view(False)])[0].status == "isolated"

import numpy as np
import pytest
from PIL import Image
from stash_ai.recognition.contact_proposals import regions, rank
from stash_ai.recognition.contact_tracks import Frame, prepare, assign


def scene(reverse=False):
    a, b = np.zeros((2, 64, 96), np.uint8)
    a[:, :48] = 1
    b[:, 48:] = 1
    pairs = rank(regions("model", [(1, 0.85, a), (2, 0.9, b)]))
    rgb = np.zeros((64, 96, 3), np.uint8)
    rgb[:, :, 0] = a * 255
    rgb[:, :, 1] = b * 255
    with Image.fromarray(rgb[:, ::-1] if reverse else rgb) as image:
        return prepare(image, pairs, np.zeros((2, 16, 4, 6)))


def test_swapped_sides_gap_and_order_independence():
    frames = [scene(), None, scene(True), scene()]
    for group in (frames, frames[::-1], frames[2:] + frames[:2]):
        results = assign(group)
        first = next(r for r in results if r)
        for f, r in zip(group, results):
            if f is None:
                assert r is None
                continue
            assert r.status == "candidate"
            assert (r.ordered[0].instance != first.ordered[0].instance) == (
                (f is frames[2]) != (group[0] is frames[2])
            )


def test_ties_and_too_few_cues_are_explicit():
    f = scene()
    unsure = Frame(f.pairs, np.zeros_like(f.differences))
    assert assign([f, None])[0].status == "isolated"
    assert assign([None, None]) == [None, None]
    assert all(r.status == "ambiguous" for r in assign([f, unsure]))
    with pytest.raises(ValueError):
        assign([f] * 13)
    with Image.new("RGB", (96, 64)) as image:
        with pytest.raises(ValueError):
            prepare(image, f.pairs, np.full((2, 16, 4, 6), np.nan))


def test_other_cues_can_rescue_a_lower_ranked_pair():
    from dataclasses import replace

    pair = scene().pairs[0]
    common = Frame((pair,), np.array([[1.0, 0.0]]))
    second = replace(pair, score=pair.score * 0.8)
    odd = Frame((pair, second), np.array([[0.0, 1.0], [-1.0, 0.0]]))
    result = assign([common, odd, common])
    assert result[1].rank == 2 and result[1].reverse
    assert result[1].ordered[0] is second.regions[1]


def test_refinement_uses_frozen_other_frames_and_respects_orientation():
    from dataclasses import replace

    left, right = scene().pairs[0].regions
    base = scene().pairs[0]
    suspect = replace(base, overlap=0.3, regions=(left, replace(right, score=0.1)))
    clean = replace(base, score=base.score * 0.9)
    anchor = Frame((base,), np.array([[1.0, 0.0]]))
    risk = Frame((suspect, clean), np.array([[1.0, 0.0], [-1.0, 0.0]]))
    for frames in ([anchor, risk, anchor], [anchor, anchor, risk]):
        chosen = next(r for r in assign(frames) if r.refined)
        assert chosen.reverse and chosen.rank == 2
    assert not assign([anchor, risk])[1].refined
    tied = Frame((suspect, clean), np.zeros((2, 2)))
    assert not assign([anchor, anchor, tied])[2].refined


def test_border_cost_uses_scale_and_inset():
    from stash_ai.recognition.contact_tracks import _boundary

    a, b = np.zeros((2, 64, 96), np.uint8)
    a[:, :32] = 1
    b[12:52, 30:66] = 1
    outer, inner = regions("test", [(1, 0.8, a), (2, 0.8, b)])
    assert _boundary(outer) > 0 and _boundary(inner) == 0


def test_joint_retry_can_replace_a_consistent_spectator_but_needs_both_gains():
    from dataclasses import replace

    a, b = np.zeros((2, 64, 96), np.uint8)
    a[6:55, 18:48] = 1
    a[6:14, 48:73] = 1
    b[14:55, 48:78] = 1
    b[48:55, 27:48] = 1
    a[b != 0] = 0
    close = rank(regions("near", [(1, 0.8, a), (2, 0.8, b)]))[0]
    assert close.box_iou > 0.1 and close.contact > 0.5
    left, right = np.zeros_like([a, b])
    left[8:52, 4:19] = 1
    right[8:52, 74:89] = 1
    distant = rank(regions("far", [(1, 0.8, left), (2, 0.8, right)]))[0]
    distant = replace(distant, score=1.0)
    close = replace(close, score=0.8)

    def ambiguous(p):
        return Frame((distant, p), np.array([[1.0, 0.0], [-1.0, 0.0]]))

    f = ambiguous(close)
    assert not any(d.contact_retry for d in assign([f, f]))
    chosen = assign([f, None, f, f])
    assert chosen[1] is None
    assert all(d.rank == 2 and d.contact_retry for d in chosen if d)
    for partial in (replace(close, contact=0.1), replace(close, regions=distant.regions)):
        original = assign([ambiguous(partial)] * 4)
        assert all(d.rank == 1 and not d.contact_retry for d in original)

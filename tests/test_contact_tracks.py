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

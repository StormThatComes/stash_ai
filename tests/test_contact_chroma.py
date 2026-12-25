from dataclasses import replace
import numpy as np
from stash_ai.recognition.contact_chroma import resolve
from stash_ai.recognition.contact_tracks import Assignment
from tests.test_contact_tracks import scene


def clip():
    source = scene()
    # Synthetic garments in nonadjacent green and violet bins.
    colors = np.zeros((2, 2, 12))
    colors[:, 0, 4] = 100
    colors[:, 1, 10] = 100
    a = replace(source, pairs=source.pairs * 2, chroma=colors)
    b = replace(a, chroma=colors[:, ::-1].copy())
    c = replace(a, chroma=colors.copy())
    c.chroma[0, 0, 10] = 120
    c.chroma[0, 1, 10] = 0
    return [a, b, c], [Assignment(a.pairs[0], False, 1, 0.02, "candidate")] * 3


def test_repeated_opposed_hues_correct_a_swap_and_a_merged_region():
    frames, decisions = clip()
    updated = resolve(frames, decisions)
    assert [d.reverse for d in updated] == [False, True, False]
    assert [d.rank for d in updated] == [1, 1, 2]
    assert all(d.color_retry and d.margin == 0.02 for d in updated)
    assert decisions[2].rank == 1


def test_color_does_not_override_strong_or_incomplete_context():
    frames, choices = clip()
    strong = [replace(d, margin=0.1) for d in choices]
    assert resolve(frames, strong) == strong
    incomplete = [replace(d, status="ambiguous") for d in choices]
    assert resolve(frames, incomplete) == incomplete
    for f in frames:
        f.chroma[:, :, 9] = f.chroma[:, :, 10]
    assert resolve(frames, choices) == choices
    for f in frames:
        f.chroma.fill(0)
    assert resolve(frames, choices) == choices


def test_gray_view_cannot_borrow_orientation_from_the_others():
    frames, choices = clip()
    frames[2].chroma.fill(0)
    assert resolve(frames, choices) == choices

import numpy as np
import pytest
from stash_ai.recognition.contact_proposals import regions, rank


def pool():
    a, b, c = np.zeros((3, 65, 123), dtype=np.uint8)
    a[6:60, 25:61] = 1
    b[5:62, 61:94] = 1
    c[:20, :16] = 1
    return list(
        regions(
            "side",
            [
                (3, 0.72, np.rot90(a)),
                (4, 0.73, np.rot90(b)),
                (5, 0.99, np.rot90(c)),
                (6, 0.95, np.rot90(a | b)),
            ],
            1,
        )
    )


def test_contact_beats_referee_and_duplicate():
    items = pool()
    best = rank(items)[0]
    assert [r.instance for r in best.regions] == [3, 4]
    assert best == rank(reversed(items))[0]
    assert best.overlap == 0 and best.regions[0].bounds == (25, 6, 61, 60)
    assert best.regions[0].mask().shape == (65, 123)
    assert best.regions[0].mask().sum() == 54 * 36
    assert not rank([items[0], items[-1]])


def test_empty_misaligned_or_missing_pair():
    a = pool()[0]
    assert not rank([])
    assert not rank([a])
    assert not list(regions("x", [(0, float("nan"), a.mask()), (1, 0.9, a.mask() * 0)]))
    with pytest.raises(ValueError):
        rank([a, a])
    with pytest.raises(ValueError):
        rank([a, *regions("other", [(1, 0.8, a.mask().T)])])


def test_native_mask_and_context_after_quarter_turn():
    from PIL import Image
    from contextlib import contextmanager
    from stash_ai.recognition.contact_proposals import from_segmenter

    item = pool()[1]

    class Net:
        @contextmanager
        def frame(self, im):
            self.instance_ids = [item.instance]
            self.masks = [np.packbits(np.rot90(item.mask(), 3))]
            self.scores = [item.score]
            assert im.size == item.size[::-1]
            yield
            self.done = True

    net = Net()
    with Image.new("RGB", item.size) as image:
        [result] = from_segmenter(net, image, "m", 3)
        assert np.array_equal(item.mask(), result.mask())
        assert net.done and image.getpixel((1, 1)) == (0, 0, 0)


def test_repeated_queries_cannot_fill_the_shortlist():
    from dataclasses import replace

    a, b, spectator, _ = pool()
    duplicates = [replace(a, instance=10 + i) for i in range(90)]
    candidates = [b, spectator, *duplicates]
    pairs = rank(candidates, limit=6)
    assert len(pairs) == 6
    assert pairs == rank(reversed(candidates), limit=6)
    assert pairs[0] == rank(candidates, limit=1)[0]
    assert all(p.score >= q.score for p, q in zip(pairs, pairs[1:]))
    assert any(spectator in p.regions for p in pairs)
    for limit in (2, 3, 5, 80):
        assert len(rank(candidates, limit=limit)) == limit

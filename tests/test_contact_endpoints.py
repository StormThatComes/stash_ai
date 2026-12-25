import numpy as np
from stash_ai.recognition.contact_proposals import Pair, regions
from stash_ai.recognition.contact_tracks import Assignment, Frame
from stash_ai.recognition.contact_endpoints import rescue


def setup_clip():
    def pair(name, spans, score=1):
        def mask(left, right):
            m = np.zeros((64, 96), np.uint8)
            m[5:58, left:right] = 1
            return m
        items = regions(name, [(i, 0.9, mask(*s)) for i, s in enumerate(spans)])
        return Pair(tuple(items), score, 0)

    bad = pair("miss", [(8, 41), (71, 79)])
    proposal = pair("recovery", [(45, 70), (8, 45)], 0.7)
    nearby = pair("adjacent", [(8, 45), (45, 70)])
    other = pair("other", [(50, 73), (73, 92)])
    frames = [Frame((p,), np.ones((1, 2))) for p in (other, other, nearby)]
    frames.append(Frame((bad, proposal), np.ones((2, 2))))
    results = [Assignment(f.pairs[0], False, 1, 0.1, "candidate") for f in frames]
    return frames, results


def test_endpoint_rescue_needs_a_unique_neighbor_and_two_improvements():
    frames, results = setup_clip()
    out = rescue(frames, results)
    assert out[-1].reverse and out[-1].endpoint_retry and out[-1].rank == 2
    assert out[:-1] == results[:-1]
    assert rescue(frames[::-1], results[::-1]) == out[::-1]
    assert not results[-1].endpoint_retry
    results[0] = results[2]
    assert rescue(frames, results) == results


def test_partial_or_short_clip_cannot_change_endpoint():
    frames, results = setup_clip()
    assert rescue(frames[1:], results[1:]) == results[1:]
    results[0] = None
    assert rescue(frames, results) == results

import numpy as np
from stash_ai.recognition.rf_contact_islands import decode, islands
from stash_ai.recognition.rf_negative_mask import replay
from tests.test_recognition_rf_workflow import pipeline


def test_island_needs_consensus_and_replays_without_connected_cuts():
    wf = pipeline(rf_negative_min_mask_score=.6)
    raw = np.zeros((110, 110), bool)
    raw[5:100, 5:85] = True
    raw[40:80, 90:94] = True
    keep = raw.copy()
    keep[:, 80:] = False
    remove = ~keep
    record = dict(own=[[20, 20]], protected=[[20, 20]], rival=[[91, 60]],
                  island_views=[dict(angle=0, rival=[[91,60]]), dict(angle=90, rival=[[92,61]])])
    def respond(scores):
        attempts = iter(scores)
        wf.prompted = lambda image, pos, neg: (keep if pos[0][0] < 30 else remove, next(attempts))
    respond([.9]*4)
    result = decode(wf, None, raw, record)
    assert record['removed_pixels'] == 160
    assert result[50, 84] and not result[50, 92]
    respond([.9]*4)
    np.testing.assert_array_equal(replay(wf, None, raw, record), result)
    respond([.9,.9,.9,.4])
    assert replay(wf, None, raw, record) is None
    assert not list(islands(raw, [[91, 50]]))
    raw[60, 85:91] = True
    assert not list(islands(raw, [[20, 20]]))

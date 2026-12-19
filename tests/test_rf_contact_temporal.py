from types import SimpleNamespace

import numpy as np
from PIL import Image

from stash_ai.recognition.perspective_shots import advance
from stash_ai.recognition.rf_contact_temporal import lost, measure
from stash_ai.recognition.temporal_prompts import capture
from tests.test_recognition_rf_workflow import BOX, pipeline, pose_points, prediction


def test_temporal_measurement_needs_a_matched_continuous_cue_and_a_current_bone():
    xy = pose_points()
    state = SimpleNamespace(settings=pipeline().settings, trace=[{}], active={0}, bounds=[BOX])
    with Image.new('RGB', (160, 100)) as image:
        image._recognition_scan = 's'
        image._recognition_cue_signature = advance(image, 0, None, evidence=True)
        before = capture(image, [BOX], xy[None], np.ones((1, 17), bool))
        image._recognition_cue_signature = advance(image, 1, image._recognition_cue_signature, evidence=True)
        now = capture(image, [BOX], xy[None], np.ones((1, 17), bool))
    raw = prediction(xy)
    measure(state, raw, ([before], now))
    assert 9 in {s['joint'] for s in state.trace[0]['temporal_segments']}
    state.trace = [{}]
    measure(state, raw, ([before], (('s', 1, 100, *now[0][3:]), now[1])))
    assert not state.trace[0]
    raw[1][0, 7] = 0
    measure(state, raw, ([before], now))
    assert 9 not in {s['joint'] for s in state.trace[0].get('temporal_segments', [])}


def test_temporal_guard_checks_interior_ownership_with_crop_offsets():
    trace = dict(temporal_segments=[dict(points=[[10, 12], [18, 12]], joint=15)])
    old = np.ones((5, 9), bool)
    new = np.ones((5, 10), bool)
    new[2, 3:8] = False
    assert lost(trace, old, new, [10, 10], [9, 10])
    assert not lost(trace, old, old, [10, 10], [10, 10])
    assert lost(trace, old, old, [10, 10], [10, 10], (~new, [9, 10]))
    assert not lost({}, old, new)

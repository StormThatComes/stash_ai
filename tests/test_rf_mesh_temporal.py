from types import SimpleNamespace as NS
import numpy as np
from PIL import Image

from stash_ai.recognition.perspective_shots import advance
from stash_ai.recognition.rf_mesh_quality import measure
from stash_ai.recognition.rf_mesh_temporal import references
from stash_ai.recognition.temporal_prompts import capture
from tests.test_rf_mesh_quality import BOX, pose_points, mask


def test_temporal_fit_aligns_motion_and_excludes_cuts_ambiguity_and_missing_joints():
    valid = np.ones(17, bool)
    xy = pose_points()
    moved = xy + [4, 2]
    box = np.array(BOX) + [4, 2, 4, 2]
    with Image.new('RGB', (160, 100)) as im:
        im._recognition_scan = 's'
        im._recognition_cue_signature = advance(im, 0, None, evidence=True)
        prev = capture(im, [BOX], xy[None], valid[None])
        im._recognition_cue_signature = advance(im, 1, im._recognition_cue_signature, evidence=True)
        now = capture(im, [box], moved[None], valid[None])
    state = NS(settings=dict(rf_contact_mesh_temporal=True), contact_window=([prev], now))
    poses = [(moved, valid)]
    refs = references(state, [box], poses, {})[0]
    assert 15 in refs
    np.testing.assert_allclose(refs[15], moved[15])
    wrong = moved.copy()
    wrong[15] += 12
    a = measure(moved, mask(), box, (160, 100), poses[0], temporal=refs)[0]
    b = measure(wrong, mask(), box, (160, 100), poses[0], temporal=refs)[0]
    assert a['temporal'] > b['temporal']
    valid[15] = False
    assert 15 not in references(state, [box], poses, {})[0]
    assert not references(state, [box]*2, poses*2, {})
    state.contact_window = ([prev], (('s',1,99,*now[0][3:]), now[1]))
    assert not references(state, [box], poses, {})
    state.contact_window = ([None, None], now)
    assert not references(state, [box], poses, {})

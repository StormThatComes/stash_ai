import numpy as np
from stash_ai.recognition.rf_limb_width import profile
from stash_ai.recognition.rf_contact_signals import leg_profile


def test_fused_legs_without_ankle_and_after_rotation():
    xy = np.zeros((17, 2))
    xy[11:] = [(65, 54), (119, 54), (65, 119), (119, 119), (65, 184), (119, 184)]
    valid = np.arange(17) >= 11
    mask = np.zeros((224, 200), bool)
    mask[39:70, 51:132] = mask[54:195, 56:74] = mask[54:195, 110:128] = True
    assert not profile(mask, xy, valid)
    mask[54:195, 38:56] = True
    assert not leg_profile(mask, xy, valid)['flagged']
    assert [r['segment'] for r in profile(mask, xy, valid)] == [[11, 13], [13, 15]]
    valid[15] = False
    rotated = np.stack([xy[:, 1], 199-xy[:, 0]], axis=1)
    assert profile(np.rot90(mask), rotated, valid)[0]['segment'] == [11, 13]
    mask[54:195, 38:56] = False
    mask[54:195, 47:83] = True
    assert not profile(mask, xy, valid)  # equally wide, centered leg


def test_frame_edge_is_not_a_measured_contour():
    mask = np.zeros((120, 70), bool)
    xy = np.zeros((17, 2))
    xy[[11, 13]] = [(30, 10), (30, 90)]
    valid = np.isin(np.arange(17), [11, 13])
    mask[:, :40] = True
    assert not profile(mask, xy, valid)
    mask[:, :1] = False
    assert profile(mask, xy, valid)

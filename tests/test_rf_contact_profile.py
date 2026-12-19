import numpy as np
import pytest
from stash_ai.recognition.rf_contact_signals import leg_profile


@pytest.mark.parametrize('angle', range(4))
def test_three_sustained_bands_survive_quarter_turns(angle):
    mask = np.zeros((150, 150), bool)
    for x in (40, 70, 100):
        mask[35:132, x:x+12] = True
    xy = np.zeros((17, 2))
    xy[11:17] = [[46, 40], [106, 40], [46, 80], [106, 80], [46, 126], [106, 126]]
    for _ in range(angle):
        mask = np.rot90(mask)
        xy = np.column_stack((xy[:, 1], 149-xy[:, 0]))
    valid = np.ones(17, bool)
    assert leg_profile(mask, xy, valid)['flagged']
    valid[15] = False
    assert leg_profile(mask, xy, valid) is None


def test_two_legs_and_a_short_crossing_do_not_trigger():
    mask = np.zeros((170, 140), bool)
    mask[20:155, 20:40] = mask[20:155, 100:120] = True
    mask[110:113, 60:80] = True
    xy = np.zeros((17, 2))
    xy[11:17] = [[30, 25], [110, 25], [30, 80], [110, 80], [30, 140], [110, 140]]
    assert not leg_profile(mask, xy, np.ones(17, bool))['flagged']

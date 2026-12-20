from types import SimpleNamespace as NS
import numpy as np

from stash_ai.recognition import rf_contact_rtmo
from stash_ai.recognition.rf_mesh_rgb import match, references, checked_confidence
from stash_ai.recognition.refinement_budget import Budget
from tests.test_rf_mesh_quality import BOX, pose_points


def test_reject_ambiguous_or_copied_skeletons_and_allow_legs_only():
    xy = pose_points()
    valid = np.arange(17) >= 11
    view = (0, xy[None], np.ones((1,17)), np.ones(1))
    assert 0 in match(view, [BOX], [(xy, valid)], (160,100))
    assert not match(view, [BOX]*2, [(xy, valid)]*2, (160,100))
    assert not match(view, [BOX], [(xy, ~valid & (np.arange(17)<5))], (160,100))
    twin = (0, np.stack([xy, xy]), np.ones((2,17)), np.ones(2))
    assert not match(twin, [BOX], [(xy, valid)], (160,100))


def test_unmasked_view_reused_and_conflict_cannot_prompt(monkeypatch):
    xy = pose_points()
    raw = xy.copy()
    raw[15, 0] += 18
    poses = [(xy, np.ones(17, bool))]
    calls = []
    def predict(*args):
        calls.append(args[2])
        return (args[2], raw[None], np.ones((1,17)), np.ones(1))
    monkeypatch.setattr(rf_contact_rtmo, '_predict', predict)
    state = NS(image=NS(size=(160,100)), settings=dict(rf_contact_mesh_rgb_verification=True))
    allowance = Budget(state.image, state.settings)
    state.image._recognition_retry_budget = allowance
    assert not references(state, [BOX], poses, allowance, 16, {})
    refs = references(state, [BOX], poses, allowance, 2, {})
    assert checked_confidence([np.ones(17)], poses, refs, [BOX])[0][15] == 0
    assert len(rf_contact_rtmo.views(state)) == 4 and calls == [0, 180, 90, 270]

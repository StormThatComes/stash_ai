from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from stash_ai.recognition import rf_contact_mesh as mesh
from stash_ai.recognition.refinement_budget import budget
from stash_ai.recognition.rf_instances import Proposal
from stash_ai.recognition.rf_seg_rotation import Pair


def test_project_rejects_bad_depth_and_uses_camera_center():
    body = dict(pred_vertices=[[-1, -1, 0], [1, -1, 0], [0, 1, 0]],
                pred_cam_t=[0, 0, 2], focal_length=12)
    out = mesh.project(body, [[0, 1, 2]], (40, 20))
    assert out.shape == (20, 40) and out[10, 20] and not out[10, 0]
    for depth in (0, -1, float('nan')):
        body['pred_cam_t'][2] = depth
        assert mesh.project(body, [[0, 1, 2]], (40, 20)) is None


def example(image, budget=4, duplicate=False):
    own = np.zeros((20, 40), bool)
    own[:, :15] = True
    peer = np.fliplr(own).copy()
    contaminated = own.copy()
    contaminated[:, 25:29] = True
    def pair(mask):
        return Pair(0, (Proposal(1, mask, .9), Proposal(2, peer & ~mask, .9)), 1., .9)
    model = SimpleNamespace(predict=lambda image, boxes: [own, own if duplicate else peer])
    state = SimpleNamespace(image=image, workflow=SimpleNamespace(contact_mesh=model),
                            settings=dict(max_retry_jobs_per_cue=budget))
    return state, [((3, .81, 1.), pair(contaminated)), ((3, .80, .99), pair(own))]


def test_mesh_changes_only_close_pairs_and_shares_cue_budget():
    with Image.new('RGB', (40, 20)) as image:
        state, ranked = example(image)
        assert mesh.choose(state, [(ranked[0][0], ranked[0][1]), ((2, .8, 1.), ranked[1][1])], {}) is ranked[0][1]
        assert budget(image, state.settings).remaining == 4
        report = {}
        assert mesh.choose(state, ranked, report) is ranked[1][1]
        assert report['mesh'] == 'preferred_alternative'
        assert mesh.choose(state, ranked, {}) is ranked[1][1]
        assert budget(image, state.settings).remaining == 2


@pytest.mark.parametrize('jobs,duplicate,reason', [(3, False, 'budget'), (4, True, 'ambiguous')])
def test_unavailable_evidence_preserves_base_ranking(jobs, duplicate, reason):
    with Image.new('RGB', (40, 20)) as image:
        state, ranked = example(image, jobs, duplicate)
        report = {}
        assert mesh.choose(state, ranked, report) is ranked[0][1]
        assert report['mesh'] == reason


def test_subtraction_requires_own_and_rival_anchors():
    with Image.new('RGB', (40, 20)) as image:
        state, ranked = example(image)
        a, b = ranked[1][1].proposals
        xy = np.array([[[5, 6], [6, 8], [7, 9]], [[35, 6], [36, 8], [37, 9]]])
        check = SimpleNamespace(state=state, bounds=[a.extent(), b.extent()], xy=xy, valid=np.ones((2, 3), bool))
        assert not mesh.conflicts(check, 0, a.mask | b.mask, a.mask, {})
        assert mesh.conflicts(check, 0, a.mask | b.mask, b.mask, {})
        check.valid[1, 0] = False
        assert not mesh.conflicts(check, 0, a.mask | b.mask, b.mask, {})


def test_missing_or_unrecognized_weights_never_load(tmp_path):
    with pytest.raises(ValueError, match='Missing'):
        mesh.verify(tmp_path)
    (tmp_path / 'model.ckpt').write_bytes(b'test')
    with pytest.raises(ValueError, match='Unrecognized'):
        mesh.verify(tmp_path)
    with pytest.raises(ValueError, match='CUDA'):
        mesh.Mesh(None, 'cpu')

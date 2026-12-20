from contextlib import contextmanager
from types import SimpleNamespace as NS

import numpy as np
from PIL import Image
import pytest
import torch

from stash_ai.recognition import rf_contact_mesh as mesh, sam_3d_body_passes as passes
from stash_ai.recognition.pose_refinement_config import contract
from stash_ai.recognition.refinement_budget import budget
from tests.test_rf_mesh_prompts import pipeline
from tests.test_rf_mesh_quality import BOX, body, pose_points, mask


def test_encoder_reused_only_for_one_batch_and_explicit_no_mask_path():
    calls = []
    def backbone(rgb, extra_embed):
        calls.append(rgb)
        return rgb
    def forward(batch, decoder_type):
        assert decoder_type == 'body'
        return passes.encode(backbone, 4, None, batch), batch['mask_score'].item()
    batch = dict(_stash_encoder={}, mask_score=torch.ones(1, 1))
    session = passes.Passes(NS(forward_step=forward), batch)
    assert session.run(True) == (4, 1.)
    assert session.run(False) == (4, 0.)
    assert session.run(True) == (4, 1.)
    assert calls == [4]
    assert passes.encode(backbone, 7, None, {}) == 7 and calls == [4, 7]


@pytest.mark.parametrize('mode,raised,jobs,expected', [
    ('dual', False, 4, 2), ('adaptive', True, 4, 2),
    ('adaptive', False, 4, 1), ('dual', True, 2, 1)])
def test_comparison_respects_risk_and_reserve(monkeypatch, mode, raised, jobs, expected):
    w, _ = pipeline(rf_contact_mesh_mode=mode, rf_contact_mesh_mask_conditioning=True,
                    max_retry_jobs_per_cue=jobs)
    assert contract(w.settings)['rf_contact_mesh_mode'] == mode
    assert 'rf_contact_mesh_mode' not in contract(dict(w.settings, rf_contact_mesh_anny=True))
    calls = []
    xy = pose_points()

    def run(conditioned):
        calls.append(conditioned)
        data = body(xy + (2 if conditioned else 0))
        return dict(mhr={k: torch.as_tensor(np.asarray([v])) for k, v in data.items()})

    @contextmanager
    def shared(*args):
        yield NS(run=run)

    monkeypatch.setattr(passes, 'shared', shared)
    w.contact_mesh.estimator = NS(faces=np.array([[0,1,2], [0,2,3]]))
    with Image.new('RGB', (160, 100)) as im:
        state = NS(workflow=w, image=im, settings=w.settings)
        report = {}
        result = mesh.evidence(state, [BOX], report, reserve=1, masks=[mask()],
                               poses=[(xy, np.ones(17, bool))], suspect=raised)
        assert result[0].any()
        assert calls == [True, False][:expected]
        assert report['mesh_selected'] == (['boxes'] if expected == 2 else ['RF'])
        assert budget(im, w.settings).remaining == jobs - expected

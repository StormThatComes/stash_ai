from contextlib import closing
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from stash_ai.recognition import rf_workflow
from stash_ai.recognition.inference_cache import Store, using
from stash_ai.recognition.profiling import pipeline_scope, pipeline_snapshot
from stash_ai.recognition.rfdetr_masks import RFDETRMasks
from stash_ai.recognition.rf_instances import Proposal


def segmenter():
    return RFDETRMasks(lambda _: None, 'cpu', 'fp32', .5, settings={
        'rf_mask_first': True, 'backend': 'rfdetr_seg_large', 'rf_soft_masks': True, 'rf_max_instances': 12})


def test_raw_proposals_persist_independently_of_matching_and_rotation(tmp_path):
    source, calls = segmenter(), []
    def compute(images):
        calls.append(len(images))
        return [[Proposal(9, np.ones(i.size[::-1], bool), .825,
                          np.full(i.size[::-1], 127, dtype=np.uint8))] for i in images]
    def run(images, **options):
        return source.cached_proposals(images, compute, limit=12, **options)
    with Image.new('RGB', (15, 7)) as a, Image.new('RGB', (15, 7), 'red') as b:
        with closing(Store(tmp_path/'cache', 8*1024**2)) as store, using(store), pipeline_scope(True):
            x, y = run([a, a])
            x[0].mask[:] = False
            x[0].probability[:] = 0
            assert y[0].mask.all() and y[0].probability.min() == 127
            assert pipeline_snapshot()['counts']['rf_proposal_duplicates'] == 1
        with closing(Store(tmp_path/'cache', 8*1024**2)) as store, using(store), pipeline_scope(True):
            source.settings.update(rf_rotation='targeted', rf_match_margin=.22)
            hit, miss = run([a, b])
            assert calls == [1, 1]
            assert hit[0].mask.all() and hit[0].probability.min() == 127
            assert hit[0].query == 9 and hit[0].score == .825
            assert pipeline_snapshot()['counts']['rf_proposal_hits'] == 1
            run([a], roi=[0, 0, 10, 5])
            source.precision = 'fp16'
            run([a])
            source.threshold = .65
            run([a])
            a.putpixel((0, 0), (1, 2, 3))
            run([a])
            assert calls == [1] * 6


def test_scalar_and_local_roi_skip_forwards_and_recover_corrupt_entries(tmp_path):
    import torch
    source, calls = segmenter(), []
    def forward(batch):
        calls.append(len(batch))
        return dict(pred_logits=torch.ones(1, 1, 91), pred_masks=torch.ones(1, 1, 4, 4))
    source.model = forward
    owner = SimpleNamespace(refined=SimpleNamespace(segmenter=source), settings=source.settings)
    with closing(Store(tmp_path/'cache', 8*1024**2)) as store, using(store), Image.new('RGB', (35, 40)) as image:
        for _ in range(2):
            assert rf_workflow.extract(owner, image, None)[0].mask.all()
            roi = rf_workflow.extract(owner, image, [5, 5, 25, 30])[0]
            assert roi.mask.sum() == 20*25 and roi.mask.shape == (40, 35)
        assert calls == [1, 1]
        store.db.execute("UPDATE entries SET checksum='damaged'")
        assert rf_workflow.extract(owner, image, None)[0].mask.all()
        assert calls == [1, 1, 1]


def test_empty_result_is_a_hit_and_bad_compressed_plane_is_recomputed(tmp_path):
    from stash_ai.recognition.rf_proposal_cache import _restore
    with pytest.raises(ValueError):
        _restore([(1, .9, 'text', None)], (3, 5), 1, False)
    source, calls = segmenter(), []
    def compute(images):
        calls.append(len(images))
        return [[] for _ in images]
    with closing(Store(tmp_path/'cache', 8*1024**2)) as store, using(store), Image.new('RGB', (15, 7)) as image:
        for _ in range(2):
            assert source.cached_proposals([image], compute, limit=12) == [[]]
        assert calls == [1]


@pytest.mark.parametrize('generic', [False, True])
def test_cached_proposals_skip_resident_model_acquisition(tmp_path, monkeypatch, generic):
    import torch
    from stash_ai.recognition import pmpose_pose, pose_masks, resident_models, sam_pose2seg
    from stash_ai.recognition.config import defaults
    config = SimpleNamespace(data=defaults())
    config.data['execution'].update(gpu_model_policy='sequential', sam_precision='fp32')
    source, loads = segmenter(), []
    config.data['sapiensid']['pose']['refinement'].update(source.settings, enabled=True)
    source.model = lambda batch: dict(pred_logits=torch.ones(1, 1, 91), pred_masks=torch.ones(1, 1, 4, 4))
    def loader(*args):
        loads.append(True)
        return source
    monkeypatch.setattr(sam_pose2seg, 'load', loader)
    build = pose_masks.wrap if generic else pmpose_pose._pipeline
    with Image.new('RGB', (35, 40)) as image:
        for warm in (False, True):
            with resident_models.scope(config), closing(Store(tmp_path/'cache', 8*1024**2)) as store, using(store):
                with closing(build(SimpleNamespace(), config, 'cpu')) as workflow:
                    stage = workflow.refined.segmenter
                    assert stage.model is None
                    assert rf_workflow.extract(workflow, image, None)[0].mask.all()
                    assert rf_workflow.extract(workflow, image, [5, 5, 25, 30])[0].mask.sum() == 20*25
                    assert (stage.model is None) == warm
                    assert loads == [True]

from types import SimpleNamespace
import numpy as np
from PIL import Image
import pytest

from stash_ai.recognition import rf_workflow
from stash_ai.recognition.refinement_budget import budget
from stash_ai.recognition.rf_selection import Decoder
from tests.test_recognition_rf_workflow import BOX, pipeline, mask, rf


@pytest.mark.parametrize('case', ['clean','peer_pixels','foreign_point','unresolved','no_holdout',
                                  'bad_peer','no_budget','validator','missing_kim','duplicate'])
def test_local_pair_retry_keeps_peer_and_revalidates(monkeypatch, case):
    settings = pipeline(rf_sam_fallback=False, rf_roi_padding=0.,rf_local_retry=True).settings
    cfg = SimpleNamespace(data=dict(sapiensid=dict(collection=dict(enabled=True,
        measure_kim_blur=case!='missing_kim', min_person_pixels=10),pose=dict(refinement=settings))))
    own, rival = np.array([[30.,40.],[40.,50.]]), np.array([[90.,40.],[100.,50.]])
    weak = dict(own=3, independent=int(case!='no_holdout'), regions=2, foreign_clear=True)
    target, peer = rf.Proposal(1,mask(),.55), rf.Proposal(2,mask(80,120),.95)
    calls = []

    def assess(variant):
        raw, score = variant
        if score < .8:
            return (False,score), raw, BOX, 'weak_recovery_mask', dict(recovery_check=weak)
        return (True,score), raw, BOX, 'ownership' if case=='validator' else None, {}

    def local(workflow, image, roi):
        calls.append(roi)
        assert roi == BOX
        return [rf.Proposal(2,mask(20,82) if case=='peer_pixels' else mask(),.96)]

    monkeypatch.setattr(rf_workflow, 'extract', local)
    with Image.new('RGB',(160,100)) as image:
        other = np.vstack((rival,[55,70])) if case=='foreign_point' else rival
        core = rival[:1] if case=='bad_peer' else rival
        state = SimpleNamespace(bounds=[[80,10,120,90], BOX], matches={1:target,0:peer},
            weak_support={1:(own,own),0:(core,other)}, pool=[target,peer], settings=settings,
            image=image, workflow=SimpleNamespace(config=cfg), size=image.size, indices=[0,1], trace=[{},{}])
        if case=='unresolved':
            del state.matches[0]
        if case=='duplicate':
            state.trace[0]['local_retry'] = dict(kind='weak_mask')
        budget(image, settings).remaining = int(case!='no_budget')
        record = {}
        _, checks, _ = Decoder(state).select(1, assess, own, rival, record)
        assert (checks[0][3] is None) == (case=='clean')
        assert len(calls) == int(case in ('clean','peer_pixels','foreign_point','validator'))
        if case=='clean':
            assert record['rf_roi']==BOX and not record['rf_peers']
        assert np.array_equal(peer.mask, mask(80,120))
        assert np.array_equal(target.mask, mask())


def test_prior_masks_remain_rivals_only():
    from stash_ai.recognition.config import defaults
    from stash_ai.recognition.body_observations import contract, compatible_contracts
    cfg = SimpleNamespace(data=defaults())
    body = cfg.data['sapiensid']
    body['collection'].update(enabled=True, measure_kim_blur=True)
    body['pose'].update(backend='pmpose', detector='rfdetr_xl')
    body['pose']['refinement'].update(enabled=True, backend='rfdetr_seg_large', mode='all',
                                      rf_mask_first=True, rf_local_retry=True, mask_sharpness=True)
    prior = contract(cfg, previous_isolated_retry='v8')
    assert prior != contract(cfg) and prior in compatible_contracts(cfg)[1:]


@pytest.mark.parametrize('local_peer', [False, True])
@pytest.mark.parametrize('overlap', [False, True])
def test_sam_fallback_keeps_frame_peers_after_rejected_local_retry(monkeypatch, local_peer, overlap):
    settings = pipeline(rf_sam_fallback=True, rf_roi_padding=0., rf_local_retry=True).settings
    cfg = SimpleNamespace(data=dict(sapiensid=dict(collection=dict(enabled=True,
        measure_kim_blur=True, min_person_pixels=10), pose=dict(refinement=settings))))
    own, rival = np.array([[30., 40.], [40., 50.]]), np.array([[90., 40.], [100., 50.]])
    weak = dict(own=3, independent=1, regions=2, foreign_clear=True)
    target, peer = rf.Proposal(1, mask(), .55), rf.Proposal(2, mask(80, 120), .95)
    def assess(variant, *, sam=False):
        raw, score = variant
        if sam:
            return (True, score), raw, BOX, None, {}
        reason = 'weak_recovery_mask' if score < .8 else 'ownership'
        return (False, score), raw, BOX, reason, dict(recovery_check=weak)

    monkeypatch.setattr(rf_workflow, 'extract', lambda *args: [rf.Proposal(2, mask(), .96)])
    # Even the leaking candidate avoids both negative points. Overlap with
    # the peer is visible only in the full frame, across separate query IDs.
    def prompted(*args):
        return mask(20, 88 if overlap else 78), .95
    with Image.new('RGB', (160, 100)) as image:
        state = SimpleNamespace(bounds=[[80, 10, 120, 90], BOX], matches={1: target, 0: peer},
            weak_support={1: (own, own), 0: (rival, rival)}, pool=[target, peer], settings=settings,
            local_rois={0: [80, 10, 120, 90]} if local_peer else {},
            image=image, workflow=SimpleNamespace(config=cfg, prompted=prompted),
            size=image.size, indices=[0, 1], trace=[{}, {}])
        record = {}
        _, checks, _ = Decoder(state).select(1, assess, own, rival, record)
        assert state.trace[1]['local_retry']['result'] == 'rejected'
        assert (checks[0][3] is None) == (not overlap)
        assert record['rf_fallback']['reason'] == ('shared_mask_pixels' if overlap else None)
        assert budget(image, settings).used == {'rf_local': 1, 'rf_sam': 1}


def test_frame_ownership_revisions_are_rivals_only():
    from stash_ai.recognition.config import defaults
    from stash_ai.recognition.body_observations import contract, compatible_contracts
    from stash_ai.recognition.pose_refinement_config import previous_frame_ownership
    cfg = SimpleNamespace(data=defaults())
    body = cfg.data['sapiensid']
    body['collection'].update(enabled=True, measure_kim_blur=True)
    body['pose'].update(backend='pmpose', detector='rfdetr_xl')
    mask = body['pose']['refinement']
    mask.update(enabled=True, backend='rfdetr_seg_large', rf_mask_first=True,
                rf_soft_masks=True, rf_sam_fallback=True)
    with previous_frame_ownership():
        original = contract(cfg)
    with previous_frame_ownership(1):
        interim = contract(cfg)
    keys = compatible_contracts(cfg)
    assert keys[0] == contract(cfg)
    assert len({original, interim, keys[0]}) == 3
    assert {original, interim}.issubset(keys[1:])
    mask.update(rf_sam_fallback=False, rf_soft_masks=False)
    with previous_frame_ownership():
        old = contract(cfg)
    assert contract(cfg) == old

from collections import Counter
import pytest
from stash_ai.recognition.fragmentation_records import quality_record, tally
from stash_ai.recognition.kim_retry_outcomes import stages


def sample(**overrides):
    retry=dict(kind='kim_peer_excluded',result='matched',peer_result='candidate',mask_valid=True,kim_available=True)
    retry.update(overrides)
    q=quality_record(dict(rf_local_retry=retry,rf_quality=dict(foreground=True)))
    return dict(kind='body',member='p',rejection=None,quality=q,
                decision=dict(status='accepted',reason='body_scene_core',policy_matches_current=True))


def test_count_each_step_once_with_final_membership():
    totals={}
    tally(totals,sample())
    assert all(totals['body']['kim_retry.peer.'+k]==1 for k in
               ['attempt','candidate','selected','valid_mask','kim_measured','collected','accepted'])
    assert totals['body']['kim_retry.supported.shared_foreground']==1
    assert totals['body']['kim_retry.supported.matched']==0
    assert totals['body']['kim_retry.peer.matched']==1
    row=sample()
    row['decision']['status']='withheld'
    assert 'peer.collected' in set(stages(row)) and 'peer.accepted' not in set(stages(row))
    row['quality']['rf_quality']['fallback']=True
    assert 'peer.selected' not in set(stages(row))


@pytest.mark.parametrize('outcome,attempted',[('budget',False),('contested',False),('negative_prompt_veto',False),
                                               ('no_match',True),
                                               ('lost_prompt',True),('overlap',True),('negative',True)])
def test_failed_retry_cannot_claim_later_success(outcome,attempted):
    labels=Counter(stages(sample(kind='kim_supported',result='shared_foreground',peer_result=outcome)))
    assert labels['peer.attempt']==int(attempted) and labels['peer.'+outcome]==1
    assert 'direct.accepted' not in labels and 'peer.accepted' not in labels


def test_partial_history_and_disabled_measurement():
    assert 'peer.history_unknown' in set(stages(sample(kind='kim_supported',result='shared_foreground',peer_result=None)))
    assert 'peer.kim_measured' not in set(stages(sample(kim_available=False)))
    assert not list(stages(dict(sample(),contract_matches_current=False)))


def test_negative_prompt_block_is_not_a_missing_peer_history(monkeypatch):
    from types import SimpleNamespace
    from PIL import Image
    import numpy as np
    from stash_ai.recognition import rf_workflow
    from stash_ai.recognition.rf_mask_lifecycle import retry_supported
    from tests.test_recognition_rf_workflow import pipeline, BOX, mask, rf
    settings=pipeline(rf_roi_padding=0.,rf_sam_fallback=False).settings
    monkeypatch.setattr(rf_workflow,'isolated_mask_policy',lambda _: (True,10,3))
    monkeypatch.setattr(rf_workflow,'extract',lambda *_: [rf.Proposal(2,mask(),.99)])
    with Image.new('RGB',(160,100)) as image:
        state=SimpleNamespace(bounds=[BOX],matches={},settings=settings,image=image,
                              workflow=SimpleNamespace(),size=image.size,trace=[{}])
        retry_supported(state,0,np.array([[30.,40.],[40.,50.]]),np.array([[33.,44.]]),
                        dict(support_indices=[5,11]),'missing_prompt_support')
        retry=state.trace[0]['local_retry']
        assert retry['peer_result']=='negative_prompt_veto'
        labels=set(stages(sample(**retry)))
        assert 'peer.negative_prompt_veto' in labels
        assert not labels.intersection({'peer.attempt','peer.history_unknown','direct.selected'})

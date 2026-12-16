from types import SimpleNamespace
import numpy as np
from PIL import Image
import pytest
from stash_ai.recognition.rf_selection import Decoder
from stash_ai.recognition.rf_mask_lifecycle import trace
from tests.test_recognition_rf_workflow import pipeline,BOX,mask,rf


@pytest.mark.parametrize('reason,points,allow',[
    ('missing_prompt_support',[5,11],True),('missing_independent_support',[0,5],True),
    ('missing_prompt_support',[5,6],False),('foreign_core_in_mask',[5,11],False),
    ('shared_mask_pixels',[0,5,11],False),('no_person_instances',[0,6],True)])
def test_retry_requires_own_support_and_revalidation(monkeypatch,reason,points,allow):
    from stash_ai.recognition import rf_workflow
    config=pipeline(rf_roi_padding=0.,rf_sam_fallback=False).settings
    config['min_mask_score']=.45
    policy=SimpleNamespace(data=dict(sapiensid=dict(collection=dict(enabled=True,
        measure_kim_blur=True,min_person_pixels=10,min_keypoints=3),pose=dict(refinement=config))))
    calls=[]
    def extract(*args):
        calls.append(True)
        return [rf.Proposal(2,mask(),.99)]
    monkeypatch.setattr(rf_workflow,'extract',extract)
    a=rf.Proposal(1,mask(),.7)
    with Image.new('RGB',(160,100)) as image:
        state=SimpleNamespace(bounds=[BOX], matches={0:a}, pool=[a], settings=config,
            image=image,workflow=SimpleNamespace(config=policy),size=image.size,indices=[0],trace=[{}])
        def assess(value):
            pixels,score=value
            return (False,score),pixels,BOX,reason if score<.9 else 'foreign_core_in_mask',{}
        record=dict(support_indices=points)
        _,checks,_=Decoder(state).select(0,assess,np.array([[30.,40.],[40.,50.]]),[],record)
        assert bool(calls)==allow and checks[0][3]==reason
        if allow:
            assert state.trace[0]['local_retry']['result']=='rejected'
        if reason in ('foreign_core_in_mask','shared_mask_pixels'):
            assert trace(dict(rf_pose={},reason=reason),None,None)['stage']=='owner_conflict'


def test_face_backed_retry_still_requires_kim(monkeypatch):
    from stash_ai.recognition import rf_workflow
    config=pipeline(rf_roi_padding=0.,rf_sam_fallback=False).settings
    policy=SimpleNamespace(data=dict(sapiensid=dict(collection=dict(enabled=True,
        measure_kim_blur=True,min_person_pixels=10,min_keypoints=3),pose=dict(refinement=config))))
    monkeypatch.setattr(rf_workflow,'extract',lambda *_:[rf.Proposal(2,mask(),.99)])
    a=rf.Proposal(1,mask(),.7)
    with Image.new('RGB',(160,100)) as image:
        state=SimpleNamespace(bounds=[BOX], matches={0:a}, pool=[a], settings=config,
            image=image,workflow=SimpleNamespace(config=policy),size=image.size,indices=[0],trace=[{}])
        def assess(value):
            pixels,score=value
            return (False,score),pixels,BOX,'missing_prompt_support' if score<.9 else None,{}
        record=dict(support_indices=[5],face_prompt=[0,[30.,40.]])
        _,checks,_=Decoder(state).select(0,assess,np.array([[30.,40.],[40.,50.]]),[],record)
        assert not checks[0][3]
        assert trace(dict(rf_pose=state.trace[0],mask_valid=True),object(),{})['stage']=='kim_unavailable'

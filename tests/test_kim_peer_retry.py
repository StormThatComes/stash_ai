from types import SimpleNamespace
import numpy as np
from PIL import Image
import pytest
from stash_ai.recognition.rf_mask_lifecycle import exclude_peers
from tests.test_recognition_rf_workflow import pipeline,BOX,mask,rf


@pytest.mark.parametrize('bad', ['overlap','negative','lost_prompt','budget','contested',None])
def test_new_prediction_must_preserve_ownership(monkeypatch,bad):
    from stash_ai.recognition import rf_workflow
    cfg=pipeline(rf_roi_padding=0.).settings
    cfg['max_retry_jobs_per_cue']=0 if bad=='budget' else 1
    own = mask()
    other = np.zeros_like(own)
    other[0:5,0:5]=True
    if bad=='contested':
        other[40,30]=True
    if bad=='overlap':
        own[1,1]=True
    if bad=='negative':
        own[8,8]=True
    if bad=='lost_prompt':
        own[40,30]=False
    calls=[]
    def extract(workflow,image,roi):
        calls.append(roi)
        assert image.getpixel((1,1)) == (255,255,255)
        return [rf.Proposal(10,own,.99)]
    monkeypatch.setattr(rf_workflow,'extract',extract)
    with Image.new('RGB',own.shape[::-1]) as image:
        state=SimpleNamespace(image=image,workflow=None,bounds=[BOX],settings=cfg)
        result=exclude_peers(state,0,BOX,[other],np.array([[30.,40.],[40.,50.]]),[[8,8]],{})
        assert bool(result)==(bad is None)
        assert bool(calls)==(bad not in ('budget','contested'))
        assert image.getpixel((1,1))==(0,0,0)

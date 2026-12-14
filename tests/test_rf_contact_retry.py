from types import SimpleNamespace
import pytest
from PIL import Image
from stash_ai.recognition import rf_workflow as workflow
from stash_ai.recognition.rf_instances import Proposal
from stash_ai.recognition.rf_contact_retry import retry
from tests.test_recognition_rf_workflow import pipeline,mask


@pytest.mark.parametrize('case',['distinct','overlap','budget','missing_face'])
def test_local_match_respects_original_peer_and_budget(monkeypatch,case):
    model = pipeline(rf_roi_padding=0.,rf_rotation='off')
    collection = dict(enabled=True,measure_kim_blur=True,min_person_pixels=30)
    model.config = SimpleNamespace(data=dict(sapiensid=dict(collection=collection,pose=dict(refinement=model.settings))))
    with Image.new('RGB',(160,100)) as image:
        state = workflow.Frame(model,image,[[20,10,60,90],[55,10,105,90]])
        state.active = {0,1}
        peer = Proposal(7,mask(20,60),.99)
        state.matches,state.margins = {0:peer},{0:.5}
        target = Proposal(7,mask(55 if case=='overlap' else 62,105),.99)
        if case=='budget':
            model.settings['max_retry_jobs_per_cue']=0
        monkeypatch.setattr(workflow,'faces_for',lambda im:[] if case=='missing_face' else
                            [SimpleNamespace(box=(70,30,10,10))])
        monkeypatch.setattr(workflow,'extract',lambda *a:[target])
        retry(state,None)
        assert state.matches[0] is peer
        assert (1 in state.matches) == (case=='distinct')
        if case=='distinct':
            assert state.local_rois[1]==state.bounds[1]
            assert state.trace[1]['local_retry']['result']=='matched'

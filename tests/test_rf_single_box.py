from types import SimpleNamespace
import pytest
from PIL import Image
from tests.test_recognition_rf_workflow import mask, pipeline, BOX
from stash_ai.recognition.prompt_recovery import face_inputs
from stash_ai.recognition.rf_single_box import protect


@pytest.mark.parametrize('count',[1,2])
def test_extra_head_retries_and_blocks_full_crop(monkeypatch,count):
    from stash_ai.recognition import rf_workflow as rf
    model = pipeline([(1,mask(20,60),.99)],rf_rotation='off')
    calls = []
    original = rf.extract
    def extract(workflow,image,roi):
        if roi is None:
            return original(workflow,image,roi)
        calls.append(roi)
        return []
    monkeypatch.setattr(rf,'extract',extract)
    faces = [SimpleNamespace(box=[x,13,9,10],landmarks=[]) for x in (29,47)[:count]]
    with Image.new('RGB',(160,100)) as image,face_inputs([(image,faces)]):
        record = model.predict(image,[BOX])[3][0]
        q = {}
        protect(record,q)
        assert len(calls)==count-1
        assert bool(q.get('query_only'))==(count==2)


def test_separated_retry_requires_certified_actual_input():
    record=dict(rf_pose=dict(merged_signal='extra_proposal',query=3,
                local_retry=dict(kind='single_box',result='matched')),mask_instance=3,mask_valid=True)
    q={}
    protect(record,q)
    assert q['query_only']
    q={}
    protect(dict(record,encoder_mask='valid'),q)
    assert not q.get('query_only')


def test_distinct_unused_proposal_and_verified_two_lane_transition():
    from stash_ai.recognition.rf_single_box import signals, converging
    from stash_ai.recognition.rf_instances import Proposal
    model = pipeline()
    state = SimpleNamespace(settings=model.settings, image=object(),
                            pool=[Proposal(2,mask(20,60),.99),Proposal(1,mask(60,100),.99)])
    box = [20,10,100,90]
    assert signals(state,box)[0]=='extra_proposal'
    people = [(BOX,{5:[x,32],6:[x+3,31]}) for x in (35,75)]
    prior = (('s',0,1,'',False),people)
    assert converging([prior],(('s',1,1,'',True),[]),box)
    assert not converging([prior],(('s',1,2,'',True),[]),box)


def test_ordered_retry_protects_two_converging_torsos_without_temporal_limbs():
    import numpy as np
    from stash_ai.recognition.crowded_retry import retry_people
    from tests.test_recognition_crowded_tracks import pose
    from stash_ai.recognition.crowd_context import attach_context,remember
    class Empty:
        def __init__(self,shape): self.shape=shape
        def cpu(self): return self
        def detach(self): return self
        def numpy(self): return np.empty(self.shape)
    boxes=SimpleNamespace(xyxy=Empty((0,4)),conf=Empty((0,)))
    settings=dict(max_people_per_frame=3,score_threshold=.5,
                  refinement=pipeline(rf_temporal_limbs=False).settings)
    model=SimpleNamespace(config=SimpleNamespace(data=dict(sapiensid=dict(pose=settings))),
                          pose_refiner=object(),_predict_pose=lambda crop:[SimpleNamespace(boxes=boxes)])
    original=[dict(bounds=[0,0,160,100],pose_refinement={'rf_pose':{}})]
    with Image.new('RGB',(160,100)) as image:
        for i in range(3):
            image._recognition_cue_signature=(i,0,'')
            attach_context(model,image,'s',i,i)
            if i<2:
                remember(model,image,[pose(42),pose(115)])
        [result]=retry_people(model,image,[],original)
        quality={}
        protect(result['pose_refinement'],quality)
        assert quality['query_only'] and quality['merged_pose_risk']=='converging_tracks'
        assert original[0]['pose_refinement']['rf_pose']=={}


def test_prior_pipeline_plus_kim_policy_is_a_frozen_rival_only(monkeypatch):
    from stash_ai.recognition import rf_workflow
    from stash_ai.recognition.config import defaults
    from stash_ai.recognition.body_observations import contract, compatible_contracts
    from stash_ai.recognition.pose_refinement_config import previous_rf_pipeline
    config=SimpleNamespace(data=defaults())
    body=config.data['sapiensid']
    body['collection'].update(enabled=True,measure_kim_blur=True)
    body['pose'].update(backend='pmpose',detector='rfdetr_xl')
    body['pose']['refinement'].update(enabled=True,backend='rfdetr_seg_large',mode='all',
                                      rf_mask_first=True,rf_local_retry=True,mask_sharpness=True)
    active=contract(config)
    with previous_rf_pipeline(),monkeypatch.context() as patch:
        patch.setattr(rf_workflow,'isolated_mask_policy',
                      lambda cfg: ('isolated-weak-mask-kim-v4',body['collection']['min_person_pixels']))
        old=contract(config)
    keys=compatible_contracts(config)
    assert keys[0]==active==contract(config) and old!=active and old in keys[1:]

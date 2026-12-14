from types import SimpleNamespace
import numpy as np

from stash_ai.recognition.fragmentation_records import quality_record
from stash_ai.recognition.rf_mask_lifecycle import trace
from stash_ai.recognition.rf_selection import Decoder
from tests.test_recognition_rf_workflow import pipeline, BOX, mask, rf


def test_replacement_uses_distinct_validated_instance_only_for_isolated_people():
    config = pipeline().settings
    policy = SimpleNamespace(data=dict(sapiensid=dict(collection=dict(enabled=True,
        measure_kim_blur=True,min_person_pixels=10),pose=dict(refinement=config))))
    a = rf.Proposal(1,mask(),.99)
    b = rf.Proposal(2,mask(),.98)
    state = SimpleNamespace(bounds=[BOX], matches={0:a}, pool=[a,b], settings=config,
        workflow=SimpleNamespace(config=policy), size=(160,100), indices=[0], trace=[{}])
    positive = np.array([[30.,40.],[40.,50.]])
    def assess(variant):
        raw, score = variant
        return (True,score), raw, BOX, 'missing_prompt_support' if score==.99 else None, {}
    config['rf_sam_fallback']=False
    _, checks, count = Decoder(state).select(0,assess,positive,[],{})
    assert count==2 and checks[0][4]['mask_instance']==2 and checks[0][3] is None
    assert state.trace[0]['first_rejection']=='missing_prompt_support'
    state.bounds.append(BOX)
    assert Decoder(state).select(0,assess,positive,[],{})[2]==1


def test_lifecycle_marks_the_first_loss_and_exports_only_scalar_fields():
    details = dict(rf_pose=dict(query=1),reason='missing_prompt_support')
    assert trace(details,None,None)['stage']=='validation'
    details.update(mask_valid=True,mask_instance=2)
    assert trace(details,None,None)['stage']=='foreground_unavailable'
    raw = trace(details,object(),dict(status='measured'))
    assert raw['replacement'] and raw['stage']=='measured'
    exported = quality_record(dict(rf_quality=dict(raw,mask='private',reason='/tmp/private')))
    assert 'private' not in str(exported)

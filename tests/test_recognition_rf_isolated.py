from contextlib import contextmanager
from types import SimpleNamespace
import json

import numpy as np
from PIL import Image
from stash_ai.recognition import kim_policy
from stash_ai.recognition.contact_anchors import questionable_links
from stash_ai.recognition.body_identity import defaults
from tests.test_contact_body_claims import body
from tests.test_recognition_rf_workflow import pipeline, Instances, BOX, mask


def test_isolated_kim_roi_obeys_retry_budget_and_crop():
    model = pipeline(rf_roi_padding=0.,rf_rotation='off')
    class Local(Instances):
        @contextmanager
        def frame(self, image):
            self.proposals = [] if image.width==160 else [(12,mask(20,60)[10:90,20:60],.99)]
            with super().frame(image) as source:
                yield source
    model.refined.segmenter=Local([],model.settings)
    collection = dict(enabled=True,measure_kim_blur=True,min_person_pixels=30)
    model.config = SimpleNamespace(data=dict(sapiensid=dict(collection=collection,pose=dict(refinement=model.settings))))
    with Image.new('RGB',(160,100)) as image:
        result = model.predict(image,[BOX])[3][0]
        assert result['rf_roi']==BOX
        assert result['retry_budget']['used']['rf_local']==1
        with model.mask_frame(image) as replay:
            restored,_=replay.predict_record(result,[],[])
            np.testing.assert_array_equal(restored,mask(20,60))
    collection['measure_kim_blur']=False
    with Image.new('RGB',(160,100)) as image:
        result=model.predict(image,[BOX])[3][0]
        assert 'rf_local' not in result['retry_budget']['used']


def test_all_kim_failures_keep_component_precedence():
    record=dict(method=kim_policy.METHOD,status='measured',sharp=.1,motion=.5,defocus=.4,blur=.9)
    cfg=dict(measure_kim_blur=True,max_kim_motion=.4,max_kim_blur=.5,max_kim_defocus=.3)
    assert kim_policy.failure(record,cfg)=='kim_motion'
    assert set(kim_policy.failure_codes(record,cfg))=={'person_kim_blur','person_kim_motion','person_kim_defocus'}
    assert kim_policy.failure_codes({},cfg)==['person_kim_blur_unavailable']


def test_large_gap_needs_opposite_endpoint():
    contact=body('query',1,50,'A',detected_people=2,overlap=.4)
    left,right=body('left',0,50,'A'),body('right',2,50,'A')
    left['seconds'],contact['seconds'],right['seconds']=0,5,10
    scores=SimpleNamespace(face_similarity=np.dot)
    proof={}
    assert questionable_links([left,contact],defaults(),scores,evidence=proof)=={'query'}
    assert proof['query']['temporal']['reason']=='missing_opposite_endpoint'
    assert not questionable_links([left,contact,right],defaults(),scores)
    geom=json.loads(contact['geometry'])
    geom['keypoints'][11:13]=[[-1,-1],[-1,-1]]
    contact['geometry']=json.dumps(geom)
    assert not questionable_links([left,contact,right],defaults(),scores)

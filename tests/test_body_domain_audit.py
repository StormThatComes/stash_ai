import json
from types import SimpleNamespace
import numpy as np
import pytest
from stash_ai.recognition import body_domain_audit as audit
from stash_ai.recognition.fragmentation_records import comparison,obs
from stash_ai.recognition.body_global_search import exact_pairs
from tests.test_recognition_body_global import configured


def row(key, dom, a, b):
    return dict(id=key,embedding_foreground=dom,_vector=np.array(a,dtype='<f4'),
                _owner_probe=np.array(b,dtype='<f4').tobytes())


def test_complete_bank_must_use_one_input_for_every_reference():
    query = row('secret-q','full',[1,0],[0,1])
    refs = [row('secret-a','masked',[1,0],[1,0]),row('secret-b','full',[1,0],[0,1])]
    proof = dict(weakest_id='secret-a',weakest_score=.9,bank_size=2)
    audit.local(proof,query,refs,.1)
    result = comparison({'bank_evidence':proof})['bank_evidence']
    assert result['uniform']['full']['minimum']==1
    assert result['uniform']['masked']['minimum']==0
    assert result['input_pair']['raw']==1 and result['input_pair']['adjusted']==.9
    assert result['input_pair']['left']==obs('secret-q') and 'secret' not in json.dumps(result)
    del refs[0]['_owner_probe']
    assert audit.uniform(query,refs,'full')=={'status':'bank_incomplete'}


def test_trace_original_core_only_when_requested(tmp_path):
    a = row('left','full',[1,0],[0,1])
    b = row('right','full',[1,0],[0,1])
    w = row('weak','masked',[0,1],[1,0])
    def data(ref,weak):
        return dict(refs=[ref],cores=[[ref],[weak]],support=3,faces=[],cues=set(),missing_original=False)
    banks = {'a':data(a,a),'b':data(b,w)}
    class Evidence:
        mask_penalty=.1
        limit=10
        def feature(self,r):
            return r['_vector']
        def compare(self,left,right,kind):
            score = -0.1 if right[0]['id']=='weak' else 1.
            return score,score
    cfg=configured(tmp_path)
    def run(focus):
        return next(exact_pairs([('a','b')],banks,cfg,Evidence(),trace_focus=focus))
    normal=run(None)
    detail=run({'a','b'})
    proof=detail.pop('input_pair')
    assert normal==detail and normal['minimum']==pytest.approx(-.1)
    assert proof['raw']==0 and proof['right']=='weak'
    assert audit.export(proof,reverse=True)['left']==obs('weak')
    assert audit.global_minimum(Evidence(),[a],[w],-.1,[0])==dict(status='budget')

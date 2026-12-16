from dataclasses import replace
import numpy as np
import pytest
from stash_ai.recognition.body_probe import resolve, interior
from stash_ai.recognition.body_observations import contract
from stash_ai.recognition.config import plain
from tests.test_recognition_body_collection import settings


@pytest.mark.parametrize('mode,blocked',[('audit',False),('enforce',True)])
def test_rival_is_stronger_than_original_body(mode,blocked):
    a,b = np.eye(2,4096,dtype=np.float32)
    meta = dict(_body={'face':'keep'},quality=dict(foreground_probe=dict(mode=mode)),_probe=b)
    resolve([('a',meta,a,None),('b',dict(_body={}),b,None)])
    assert '_probe' not in meta and meta['_body']['face']=='keep'
    assert bool(meta['quality'].get('query_only'))==blocked
    assert meta['quality']['foreground_probe']['status']=='rival'


def test_foreign_pixels_and_missing_core_cannot_certify_crop():
    a,b = dict(bounds=[0,0,20,20]),dict(bounds=[8,0,28,20])
    masks = {id(p):(np.ones((20,20),bool),400) for p in (a,b)}
    assert not interior(a,[a,b],masks,[(10,10)]*22)
    assert interior(a,[a,b],masks,[(3,10)]*22)


def test_contract_separates_modes(tmp_path):
    c = settings(tmp_path)
    data = plain(c.data)
    keys = set()
    for mode in ('off','audit','enforce'):
        data['sapiensid']['collection']['foreground_probe'] = mode
        keys.add(contract(replace(c,data=data)))
    assert len(keys)==3


def test_probe_is_risk_gated_and_does_not_change_nominal_embedding():
    pytest.importorskip('torch')
    pytest.importorskip('torchvision')
    from tests.test_recognition_body_collection import Persons
    from stash_ai.recognition.body_probe import prepare
    from stash_ai.recognition.encoder_resize import BodyResize
    from PIL import Image
    model = Persons()
    p = dict(bounds=[0,0,80,80])
    masks = {id(p):(np.ones((80,80),bool),6400)}
    meta = dict(quality=dict(box_overlap=0.))
    with Image.new('RGB',(80,80)) as image:
        args=(model,image,(p['bounds'],[[30,30]]*22),p,[p],masks,meta,BodyResize())
        prepare('audit',*args)
        assert not model.embedded
        meta['quality']['box_overlap']=.6
        prepare('audit',*args)
    assert model.embedded==1
    original = np.eye(1,4096,dtype=np.float32)[0]
    resolve([('sample',meta,original,None)])
    assert meta['quality']['foreground_probe']['status']=='inconsistent'
    assert not meta['quality'].get('query_only') and original[0]==1


def test_deferred_checkpoints_cannot_turn_other_cues_into_rivals():
    from collections import deque
    from stash_ai.recognition.person_pipeline import PreparedCollector
    original = np.eye(1,4096,dtype=np.float32)[0]
    pipeline = PreparedCollector.__new__(PreparedCollector)
    pipeline.db = None
    deferred = []
    pipeline.writer = lambda db,records: deferred.extend(records)
    pipeline.cues = deque()
    for i in range(2):
        meta = dict(_body={'cue':i},quality=dict(foreground_probe=dict(mode='enforce')),_probe=original)
        pipeline.cues.append(dict(sealed=True,remaining=0,rows=[[str(i),meta,original,None]]))
    pipeline.commit()
    assert len(deferred)==2
    for _,meta,_,_ in deferred:
        assert '_probe' not in meta
        assert meta['quality']['foreground_probe']['rival_score'] is None
        assert not meta['quality'].get('query_only')

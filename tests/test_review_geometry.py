import json
from zipfile import ZipFile

import pytest

from stash_ai.recognition.review_geometry import relations, temporal, Impact
from tests.test_extended_review import Catalogue, example, export


def test_competing_masks_and_missing_points_are_distinct():
    frame = dict(cue=1, faces=[dict(id='f',box=[0,0,2,2])], bodies=[
        dict(id='b',face='f',box=[0,0,2,2],mask=dict(runs=[0,1,1,2]),keypoints=[[0,0],[1,0],None]+[None]*14),
        dict(id='c',box=[1,0,3,2],mask=dict(runs=[0,4])),dict(id='d',mask={})])
    review = relations(frame)
    assert [r['face_in_mask'] for r in review['face_pose']]==[.75,.5,None]
    assert [r['selected'] for r in review['face_pose']]==[True,False,False]
    masks=review['joints'][0]['masks']
    assert masks['b'][:3]==[True,False,None] and masks['c'][:3]==[False,True,None]
    assert masks['d']==[None]*17
    assert len(list(temporal(frame,dict(frame,cue=3))))==10


def test_one_withdrawal_cannot_remove_a_second_witness():
    impact=Impact()
    for cue,people in enumerate(['aab','ab']):
        for i,p in enumerate(people):
            impact.add(dict(id=f'{cue}{i}',scene='1',cue=cue,member=p))
    rows=list(impact.results(dict(groups=[])))
    assert len(rows)==3 and {r['remaining_shared_cues'] for r in rows}=={1}
    assert [r['owner'] for r in rows if r['cue']==0]==['b']


def test_relations_without_diagram_pixels(tmp_path):
    cfg, plan = example(tmp_path)
    output=tmp_path/'contacts.zip'
    export(cfg,Catalogue(cfg).context, plan,output,mode='extended',vtt=False)
    with ZipFile(output) as z:
        assert 'vtt.html' not in z.namelist()
        assert 'withdrawals.jsonl' in z.namelist()
        assert sum(len(json.loads(r)['temporal']) for r in z.open('relations.jsonl'))==8

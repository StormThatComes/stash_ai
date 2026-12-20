from pathlib import Path
from types import SimpleNamespace
import json
from zipfile import ZipFile
from benchmarks.rf_identity_queue import queue, variants
from stash_ai.recognition.config import load
from stash_ai.recognition.tune_editor import Settings
from stash_ai.recognition.rf_single_box import protect
from stash_ai.recognition.separated_probe import request, masked
from tests.test_paired_body_banks import row


def test_independent_switches_and_legacy_default():
    cfg=load(Path(__file__).resolve().parents[1]/'facial_recognition.yml')
    editor=Settings(cfg)
    for name in ('rf_unsupported_area','rf_partial_pair_torso','rf_separated_probe'):
        editor.edit('pose.mask.'+name,'true')
        assert editor.effective().data['sapiensid']['pose']['refinement'][name]
    factors = [v.data['sapiensid']['pose']['refinement'] for _,v in variants(cfg,True)]
    assert len({(d['rf_unsupported_area'],d['rf_partial_pair_torso']) for d in factors})==4
    assert not any(d['rf_single_box_risk'] for d in factors)


def test_separated_only_and_masked_domain():
    ref=dict(mask_valid=True,mask_instance=1,rf_pose=dict(merged_signal='extra_head',unsupported_fraction=.43))
    q=dict(embedding_foreground='full')
    protect(ref,q)
    assert not request(q,ref,False)
    ref['rf_pose']['separate_queries']=[1]
    protect(ref,q)
    assert request(q,ref,False) and q['query_only']
    assert q['single_box_review']['unsupported_fraction']==.43
    x,y=[1,0],[0,1]
    bank=SimpleNamespace(modes={'a':[[dict(row(i,x,y),face_anchor=True) for i in (1,2)]],
                               'b':[[dict(row(i,y,x),face_anchor=True) for i in (3,4)]]})
    settings=dict(attach_min_support=2,min_appearance_distance=0,cohesion_threshold=.5,match_threshold=.5,ambiguity_margin=.1)
    assert masked(row(0,x,x),bank,settings)['owner']=='b'
    del bank.modes['b'][0][0]['_paired_input']
    assert masked(row(0,x,x),bank,settings)['status']=='incomplete'


def test_queue_budget(tmp_path):
    path=tmp_path/'a.zip'
    with ZipFile(path,'w') as archive:
        archive.writestr('observations.jsonl','\n'.join(json.dumps(dict(scene=s,cue=i,kind='body',
            quality=dict(detected_people=1,merged_pose_risk='extra_head'),decision=dict(witness_count=i)))
            for s in ('1','2') for i in range(4)))
    result=queue(path,1)
    assert [r['cue'] for r in result['cues']]==[3,3]
    assert result['by_people']['1']['extra_head']==8

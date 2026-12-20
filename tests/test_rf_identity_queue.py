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


def test_reviewed_negatives_and_joint_claims_enter_bounded_queue(tmp_path):
    from benchmarks.rf_identity_queue import compare_owners
    path = tmp_path/'b.zip'
    with ZipFile(path,'w') as archive:
        archive.writestr('goals.json',json.dumps(dict(observation_exclusions=[dict(physical_sample=['0'])])))
        archive.writestr('observations.jsonl','\n'.join(json.dumps(dict(id=str(i),scene='1',cue=c,kind='body',
            member=str(i),seconds=c,quality=dict(width=100+i,height=20,kim=1),decision=dict(reason=reason)))
            for i,(c,reason) in enumerate([(0,'body_core_attachment'),(1,'unconfirmed_contact_face'),
                                          (2,'joint_body_claim'),(2,'joint_body_claim')])))
    result=queue(path,2)
    assert {r['cue'] for r in result['cues']}=={0,2}
    compare_owners(result,path,path)
    assert sum(r['identity_replay']['changes']['same_id'] for r in result['cues'])==3


def test_masked_query_needs_direct_same_shot_anchors_and_is_never_promoted():
    from stash_ai.recognition.separated_probe import verify
    x=[1,0]
    rows=[dict(row(i,x,x),face_anchor=i!=1) for i in range(3)]
    for i,r in enumerate(rows):
        r.update(seconds=i,quality=json.dumps(dict(quality=dict(view_shot=0,pixel_digest=str(i),
            foreground_probe=dict(status='consistent'),single_box_review=dict(alternate_requested=i==1)))))
    frozen=SimpleNamespace(modes={'a':[[rows[0],rows[2]]]})
    settings=dict(attach_min_support=2,min_appearance_distance=0,cohesion_threshold=.5,match_threshold=.5,ambiguity_margin=.1)
    def run(cuts):
        decisions={str(i):dict(person='a',status='accepted',reason='measured_face_association',role='anchor') for i in (0,2)}
        decisions['1']=dict(person=None,status='withheld',reason='ambiguous_or_insufficient_face_body_bank',query_owner='a')
        verify(rows,decisions,frozen,settings,[(rows,[1,1])],cuts)
        return decisions['1']
    assert run([2])['status']=='withheld'
    assert run([])['role']=='auxiliary' and run([])['person']=='a' and run([])['reference_scope']=='none'

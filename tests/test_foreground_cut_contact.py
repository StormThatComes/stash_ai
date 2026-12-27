"""A newly seen contact rival must be an exclusion, never a body reference."""
import json
from types import SimpleNamespace
import pytest
from stash_ai.recognition.foreground_fragments import returns
from stash_ai.recognition.foreground_identity import Scene
from stash_ai.recognition.body_identity import defaults
from tests.test_foreground_identity import sample, change


def trial(monkeypatch, fault=None):
    rows = []
    for i in range(3):
        r, d = sample(i,person='first' if i < 2 else 'next')
        r.update(selected=True,person=d['person'],status='provisional',proof=d,
                 scan='a' if i<2 else 'b', clock_origin=0 if i<2 or fault=='reset' else 5,seconds=i*4.)
        if i==2:
            d['reason']='body_scene_core'
        g = json.loads(r['geometry'])
        g['pose_refinement'].update(separated=True,support_indices=[0,1,2,3,4,5,6,11,12])
        r['geometry']=json.dumps(g)
        change(r,mask_overlap_peak=0)
        rows.append(r)
    if fault=='split':
        rows[1].update(person='other',scan='b',clock_origin=4)
        rows[1]['proof'].update(reason='body_scene_core',person='other')
        rows[2]['clock_origin']=4
    p, d = sample(0,person=None,name='peer')
    p.update(person=None,status='withheld',selected=True,proof=d,scan='a')
    change(p,query_only=True,query_only_reason='contact_pose_recovered')
    if fault=='claimed':
        p['person']='different'
    if fault=='face':
        rows[1]['face_person']='face'
    if fault=='overlap':
        change(rows[0],mask_overlap_peak=.06)
    if fault=='one_clean':
        change(rows[1],box_overlap=.8)
    if fault=='repeat':
        change(rows[1],pixel_digest='r0')
    if fault=='frozen':
        rows[0]['selected']=False
    if fault=='joint':
        change(rows[0],contact_review=dict(stages=dict(validated=True,final_mask=True),peer_only_joints=[6]))
    cfg = dict(defaults(),match_threshold=.36,cohesion_threshold=.315,ambiguity_margin=.01,
               min_support=2,min_appearance_distance=0,scene_match_bonus=.09)
    def score(a,bs):
        b, = bs
        if 'peer' in (a['id'],b['id']):
            value=.42 if fault=='rival' else .05
        elif a['cue'] and b['cue']:
            value=.30 if fault=='weak' else .32
        else:
            value=.44
        return value,value
    for r in rows+[p]:
        r['proof'].update(status=r['status'])
    scene = Scene(rows+[p],{r['id']:r['proof'] for r in rows+[p]},cfg,
                  SimpleNamespace(compare_query=score),None,{})
    monkeypatch.setattr('stash_ai.recognition.foreground_cut_contact.separated',
                        lambda *args: fault!='bad_pixels')
    index = 1 if fault=='split' else 2
    return list(returns(scene,rows[:index]+[p],rows[index:],db=object(),room=1000000))


def test_repeated_clean_bodies_confirm_contact_without_a_new_anchor(monkeypatch):
    (reason,groups,proof), = trial(monkeypatch)
    assert reason == 'mask_fragment_return'
    assert len(groups)==1 and set(proof['witness_ids'])=={'r0','r1','r2'}
    assert proof['excluded_peer']=='peer'


@pytest.mark.parametrize('bad',['claimed','face','overlap','one_clean','repeat','frozen','joint',
                                'rival','weak','bad_pixels','reset'])
def test_respect_ownership_and_independence(monkeypatch,bad):
    assert not trial(monkeypatch,bad)


@pytest.mark.parametrize('bad',[None,'intersect','corrupt','peer_head','room','prompt'])
def test_measured_pixels_or_abstention(monkeypatch,bad):
    import numpy as np
    from stash_ai.recognition import foreground_cut_contact as cut
    left, right = [sample(0,name=k)[0] for k in ('left','right')]
    for r in (left,right):
        g=json.loads(r['geometry'])
        g['bounds']=g['pose_refinement']['bounds']=[0,0,20,20]
        g['pose_refinement'].update(mask_pixels=200,
                                  foreign_prompt_hits=int(bad=='prompt' and r is left))
        r['geometry']=json.dumps(g)
    def read(db,item):
        row, ref, _ = item
        if bad=='corrupt' and row is right:
            return
        mask=np.zeros((20,20),dtype=bool)
        start=0 if row is left else 9 if bad=='intersect' else 10
        mask[:,start:start+10]=True
        return ref['bounds'],mask
    monkeypatch.setattr(cut,'_read_mask',read)
    monkeypatch.setattr('stash_ai.recognition.foreground_body_pair._head',
                        lambda db,r,*args: None if bad=='peer_head' and r is right else False)
    assert cut.separated(None,left,right,1 if bad=='room' else 10000) is (bad is None)


def test_two_clean_singletons_evaluated_directly_without_chaining(monkeypatch):
    (reason,groups,proof), = trial(monkeypatch,'split')
    assert reason == 'mask_fragment_return'
    assert len(groups[0][1])==3 and proof['clean']==2

import json
from types import SimpleNamespace
import pytest

from stash_ai.recognition.episode_claims import condition, external, strong
from stash_ai.recognition.body_identity import defaults
from stash_ai.recognition.unopposed_claims import separated_pair
from tests.test_contact_body_claims import body
from tests.test_paired_body_banks import row


def test_hold_out_both_domains_and_retain_missing_rival():
    x,y=[1,0],[0,1]
    def ref(i, v, shot):
        r=row(i,v,v)
        r.update(face_anchor=True,quality=json.dumps({'quality':dict(view_shot=shot,pixel_digest=str(i))}))
        return r
    frozen=SimpleNamespace(settings=dict(defaults(),min_appearance_distance=0),
        modes={'a':[[ref(1,x,0),ref(2,x,1),ref(3,x,1)]], 'b':[[ref(4,y,2),ref(5,y,2)]]})
    q=ref(0,x,0)
    proof = external(q,frozen,{})
    assert proof['full']['support']==2 and strong(proof,'a',frozen.settings)
    frozen.modes['b'] = [[ref(4,y,0),ref(5,y,0)]]
    assert not strong(external(q,frozen,{}),'a',frozen.settings)


@pytest.mark.parametrize('key,value,reason', [
    ('score',.2,'mean'),('minimum',.1,'minimum'),('runner',.89,'rival'),
    ('independent_support',1,'support'),('query_owner',None,'no_owner'),('runner',None,'input_unavailable')])
def test_explain_first_failure(key,value,reason):
    d=dict(query_owner='p',score=.9,minimum=.5,threshold=.7,cohesion_threshold=.3,runner=.1,
           required_margin=.1,independent_support=3,required_support=2)
    d[key]=value
    assert condition(d)['reason']==reason


def test_both_interiors_need_separation_and_every_endpoint():
    rows = [body(i,j,30,'p' if i in 'ad' else None) for j,i in enumerate('abcd')]
    decisions = {r['id']:dict(role='anchor' if r['face_person'] else 'auxiliary',
                    reason='measured_face_association' if r['face_person'] else 'frozen_face_body_bank',
                    person='p',status='accepted') for r in rows}
    for r in rows[1:3]:
        r['geometry']=json.dumps(dict(pose_refinement=dict(mask_valid=True,mask_instance=0,rf_pose=dict(separate_queries=[0]))))
        q=json.loads(r['quality'])
        q['quality']['query_only_reason']='unresolved_single_box'
        r['quality']=json.dumps(q)
    def run(cuts=(),value=1):
        scores=SimpleNamespace(compare_query=lambda r,w: (value if r is rows[1] and w[0] is rows[3] else 1,))
        return separated_pair([(rows,[1]*3)],decisions,cuts,dict(defaults(),min_appearance_distance=0),scores)
    assert set(run())=={'b','c'}
    assert not run([2]) and not run(value=-1)
    rows[2]['geometry']='{}'
    assert not run()


def test_segment_breaks_on_missing_cue_and_cut():
    from stash_ai.recognition.episode_claims import segments
    rows = [body(str(i),i,30) for i in (0,1,2,4,5)]
    decisions = {r['id']:dict(reason='fragment_body_attachment',person='a',fragment='f') for r in rows}
    assert [len(x) for x in segments(rows,decisions,{2})]==[2,1,2]


def test_busy_body_only_core_uses_other_shots_and_keeps_anchors():
    from stash_ai.recognition.episode_claims import large_cores
    rows=[body(str(i),i,30,view_shot=i%3) for i in range(12)]
    d={r['id']:dict(reason='body_scene_core' if i<3 else 'body_core_attachment',
                    status='accepted',person='a') for i,r in enumerate(rows)}
    for i in (4,5):
        rows.append(body('peer'+str(i),i,80))
        d[rows[-1]['id']]=dict(reason='body_scene_core',status='accepted',person='b')
    scores=SimpleNamespace(compare=lambda q,refs:(-.5,-.5))
    large_cores(rows,d,[('a',rows[:3])],scores,dict(defaults(),min_appearance_distance=0,
                 attach_min_support=2),[],set())
    assert d['0']['status']=='accepted' and d['0']['shot_stability']['support']==2
    assert d['3']['reason']=='large_core_unconfirmed'

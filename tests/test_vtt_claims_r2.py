"""Small complete assignments, frozen counterfactuals and real SQLite links."""
import json
from types import SimpleNamespace as NS
from zipfile import ZipFile

import numpy as np
import pytest

from benchmarks.vtt_claim_review import review as replay
from stash_ai.recognition import claim_trials as trials, episode_claims, vtt_bank_guard
from stash_ai.recognition.body_identity import defaults
from stash_ai.recognition.database import FaceDatabase, encoded
from tests.test_contact_body_claims import body
from tests.test_paired_body_banks import row
from tests.test_vtt_bank_guard import bank_claim

S = dict(defaults(),match_threshold=.36,cohesion_threshold=.315,ambiguity_margin=.01,
         min_appearance_distance=0)
X,Y = [1.,0.],[0.,1.]


def sample(i, full=X, masked=X, shot=0):
    return dict(row(i,full,masked),face_anchor=True,geometry='{}',seconds=i,
                quality=encoded(dict(quality=dict(view_shot=shot,pixel_digest=str(i)))))


def bank():
    return NS(settings=S,modes={'a':[[sample(i,shot=1) for i in [1,2]]],
                                 'b':[[sample(i,Y,Y,1) for i in [3,4]]]})


@pytest.mark.parametrize('masked,reason', [
    ([-.8,-.6],'weak_body_alternative'),(Y,'conflicting_body_inputs')])
def test_input_disputes_remain_terminal(masked,reason):
    q = sample(10,X,masked)
    d = bank_claim(.85)
    vtt_bank_guard.review([q], {'10':d}, bank())
    assert d['reason'] == reason and d['person'] is None
    assert d['previous_attempts'][-1]['person'] == 'a'
    trials.review([q],{'10':d},{},S,bank(),reflection=.9,limit=0)
    if reason == 'weak_body_alternative':
        assert d['input_dispute']['outside'] == 'budget'
    output = {}
    trials.export(d,output)
    assert output['input_dispute']['owner'] != 'a'


@pytest.mark.parametrize('masked,reason', [
    ([-.8,-.6],'weak_fragment_alternative'),(Y,'fragment_domain_switch')])
def test_withdrawn_middle_cannot_be_a_bridge(masked,reason):
    rows = [sample(10),sample(11,X,masked),sample(12)]
    decisions = {r['id']:dict(bank_claim(.85),reason='fragment_body_attachment',fragment='f') for r in rows}
    episode_claims.review(rows,decisions,bank(),S,(),[])
    assert decisions['11']['reason'] == reason
    assert decisions['11']['outside_shot']['surviving_size'] == 0
    for oid in ['10','12']:
        proof = decisions[oid]['outside_shot']
        assert proof['segment_size'] == 3 and proof['surviving_size'] == 1
        assert proof['segment_endpoint'] and proof['endpoint_confirmed']
        assert decisions[oid]['person'] == 'a'


def ranking(*pairs):
    return [(v,v,k,[],True,v) for k,v in pairs]


def cue():
    rows = [body(str(i),9,x,detected_people=3) for i,x in enumerate((30,100,170))]
    decisions = {r['id']:dict(person=None,status='withheld',reason='body_copresence_conflict') for r in rows}
    ranks = {'0':ranking(('a',.92)), '1':ranking(('b',.85)), '2':ranking(('c',.7),('d',.699))}
    return rows, decisions, ranks


def test_partial_ownership_is_counterfactual_and_retains_invalid_rivals():
    rows,decisions,ranks = cue()
    trial,status = trials.assignments(rows,decisions,ranks,S,.9)
    assert {k:v[0] for k,v in trial.items()} == {'0':'a','1':'b'}
    assert status == 'partial'
    trials.review(rows,decisions,ranks,S,bank(),reflection=.9,limit=100)
    assert decisions['2']['joint_trial']['status'] == 'abstain'
    assert all(not d['person'] and d['status']=='withheld' for d in decisions.values())
    ranks['0'].append((.919,.8,'other',[],False,.919))
    assert set(trials.assignments(rows,decisions,ranks,S,.9)[0]) == {'1'}
    ranks = {k:ranking(*[(str(i),.9) for i in range(16)]) for k in ranks}
    # 17**3 used to exceed the Cartesian bound. Exact assignment proves the tie.
    assert trials.assignments(rows,decisions,ranks,S,.9) == ({},'ambiguous')
    # A true compatibility limit must still be distinguishable from a tie.
    ranks = {k:ranking(*[(str(i),.9) for i in range(160)]) for k in ranks}
    assert trials.assignments(rows,decisions,ranks,S,.9) == ({},'combination_limit')


@pytest.mark.parametrize('count',[5,6])
def test_large_cue_trial_reports_exact_owners_without_promoting_them(count):
    rows = [body(str(i),9,30+100*i,detected_people=count) for i in range(count)]
    decisions = {r['id']:dict(person=None,status='withheld',reason='body_copresence_conflict')
                 for r in rows}
    ranks = {k:ranking(*[(v,.91 if v==k else .44) for v in decisions]) for k in decisions}
    trials.review(rows,decisions,ranks,S,bank(),reflection=.9,limit=0)
    for k,d in decisions.items():
        assert d['joint_trial']['participants']==count and d['joint_trial']['owner']==k
        assert d['joint_trial']['outside']=='missing_input' and not d['joint_trial']['confirmed']
        assert d['person'] is None and d['status']=='withheld'


def test_measured_lock_and_spatial_obstacle():
    rows,d,ranks = cue()
    rows[-1] = body('2',9,170,query_only=True,detected_people=3)
    del ranks['2']
    assert set(trials.assignments(rows,d,ranks,S,.9)[0]) == {'0','1'}
    rows[-1] = body('2',9,115,query_only=True)
    assert not trials.assignments(rows,d,ranks,S,.9)[0]
    rows[-1] = body('2',9,170,query_only=True,expected_people=4)
    assert trials.assignments(rows,d,ranks,S,.9)[1] == 'incomplete_cue'
    rows[-1] = body('2',9,170,'a')
    d['2'].update(reason='measured_face_association',person='a',status='accepted')
    assert set(trials.assignments(rows,d,ranks,S,.9)[0]) == {'1'}


def test_two_conflicting_bodies_require_fresh_off_shot_votes():
    rows = [body('10',10,30),body('11',10,150)]
    for i,r in enumerate(rows):
        r.update(embedding_foreground='full',_paired_input=np.array(X,dtype='<f4').tobytes(),
                 _vector=np.array(X,dtype='<f4'),pixel_digest=str(10+i))
    d = {r['id']:dict(reason='body_copresence_conflict',status='withheld',person=None) for r in rows}
    ranks = {'10':ranking(('a',.86)), '11':[(.13,.13,'a',[],False,.13)]}
    trials.review(rows,d,ranks,S,bank(),reflection=.9,limit=100)
    assert d['10']['joint_trial']['confirmed'] and not d['10']['person']
    assert d['11']['joint_trial']['status']=='abstain'
    assert not d['11']['person']


@pytest.mark.parametrize('field,value,reason', [
    ('score',.1,'mean'),('minimum',.1,'cohesion'),('independent_support',1,'support'),
    ('owner_admissible',True,'admissible')])
def test_margin_cause_keeps_the_raw_runner(field,value,reason):
    evidence = dict(owner_admissible=False,score=.78,minimum=.5,independent_support=2)
    evidence[field] = value
    proof = dict(required_support=2,threshold=.36,cohesion_threshold=.315,runner=.78,
                 rival_evidence=evidence,failed_checks=['margin'],query_owner='a',rival='b',
                 reason='ambiguous_or_insufficient_face_body_bank',status='withheld')
    q = sample(10)
    frozen = bank()
    frozen.modes['b'] = [[sample(5,Y,Y,0)]]
    trials.review([q],{'10':proof},{},S,frozen,reflection=.9,limit=100)
    assert proof['rival_review']['cause'] == reason and proof['runner'] == .78
    if reason=='support':
        assert proof['rival_review']['outside'] == 'incomplete'


def test_scene_anchor_witness_has_local_origin_and_remains_in_bank(tmp_path):
    from tests.test_recognition_body_identity import configuration, scene
    from tests.test_recognition_body_face_witnesses import face
    from stash_ai.recognition.body_face_witnesses import current
    from stash_ai.recognition.fragmentation_audit import body_origin
    config = configuration(tmp_path)
    with FaceDatabase(config.database) as state:
        db = state.connection
        db.execute("INSERT INTO people VALUES ('a','scope','ns',1,NULL,'a')")
        item,bodies = scene(db,config,scene='s')
        face(db,item['scan'],0,'linked')
        db.execute("UPDATE body_observations SET face='linked' WHERE id=?",(bodies[0],))
        db.execute("INSERT INTO body_members(observation,person,role,status,policy,proof) VALUES "
                   "(?,'a','anchor','accepted','p',?)",(bodies[0],encoded(dict(
                       reason='measured_face_association',reference_scope='scene'))))
        witness, = current(db,'a',config.data['clustering'],'[]',1000000,0)
        assert witness['body_links']==[bodies[0]]
        assert body_origin(db,witness,'a',{})=='scene_anchor_link'
        assert body_origin(db,dict(witness,inherited=True),'a',{})=='historical'


def test_only_scene_link_blocks_despite_independent_evidence(tmp_path):
    from stash_ai.recognition.fragmentation_audit import veto
    from stash_ai.recognition.isolated_face_veto import simulate
    from tests.test_recognition_merge_report import seeded
    config,people = seeded(tmp_path,[[1.,0.],[1.,0.]])
    with FaceDatabase(config.database) as state:
        db = state.connection
        sides = [dict.fromkeys([r[0] for r in db.execute(
            'SELECT observation FROM members WHERE person=?',(p,))],'strict') for p in people]
        oid = next(iter(sides[1]))
        sides[1][oid] = 'scene_anchor_link'
        db.execute("UPDATE observations SET quality=json_set(quality,'$.view_shot',1)")
        db.execute("UPDATE observations SET embedding=?,quality=json_set(quality,'$.view_shot',2) WHERE id=?",
                   (np.array([-1.,0.],'<f4').tobytes(),oid))
        result = veto(db,sides,0.,9,match_threshold=.9)
        assert result['violations']==3
        assert result['omit_endpoint'][1]['scene_anchor_review']['independent_links'] >= 1
        proof = dict(face_veto=result,support=[3,3],blockers=['face_contradiction'],
                     match_margin=.2,cohesion_margin=.1)
        trial, = simulate('body_global',proof)
        assert 'scene_anchor_link' in trial['blockers'] and not trial['eligible_for_replay']


def test_replay_never_claims_an_unlabelled_recovery(tmp_path):
    path = tmp_path/'controls.zip'
    goals = dict(groups=[dict(index=1,members=[dict(identity='a')]),dict(index=2,members=[dict(identity='b')])],
                 observation_exclusions=[dict(requested=['1'],group=1)])
    with ZipFile(path,'w') as archive:
        archive.writestr('goals.json',json.dumps(goals))
        archive.writestr('observations.jsonl','\n'.join(json.dumps(dict(id=str(i),kind='body',
            scene=2,cue=3,decision=dict(joint_trial=dict(status='partial',owner=owner,outside='confirmed'))))
            for i,owner in enumerate(('a','b'),1)))
    counts = replay(path)['joint_trial.partial']
    assert counts['unscored']==counts['violation']==counts['violating_pairs']==counts['scenes']==1

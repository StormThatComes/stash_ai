import json
import numpy as np
from stash_ai.recognition.face_experiments import tail, profiles, rescore_rival, balance
from stash_ai.recognition.config import defaults


def rows(n, shot=True):
    return [dict(id=str(i),seconds=i,scan='s',scene='1',cue=i,quality=json.dumps(
        dict(view_shot=i//2 if shot else None)),geometry='[]',vector=np.array([1.,0.])) for i in range(n)]


def test_small_contradictory_tail_cannot_be_ignored():
    a,b=rows(40),rows(40)
    a[0]['vector']=np.array([-1.,0.])
    result=tail(a,b,.2,.1)
    assert result['p05']>.9 and result['fraction_below']==.025
    assert not result['cohesion_preserved'] and result['weak_by_shot']
    assert result['weighted_floor']>=.2


def test_pose_profiles_keep_actual_counts_and_omit_dominant_shot():
    data=rows(6)
    variants,details=profiles(data,defaults()['clustering'])
    assert details['balanced']['input']==3
    assert details['omit_dominant']['input']==4
    assert details['reverse']['input']==6
    assert data[0]['id']=='0' and data[-1]['id']=='5'
    assert not balance(rows(2,False))
    assert not tail(rows(5,False),rows(4),.2,.1)['measured_shots']


def test_missing_rival_evidence_preserves_veto():
    proof=rescore_rival(None,[],dict(nearest_rival=dict(score=.48,medoids=['x','y'])),.2,.1)
    assert proof['raw_score']==.48 and proof['veto_preserved']
    assert proof['status']=='insufficient_evidence'


def test_complete_export_explains_every_pair_and_does_not_train(tmp_path):
    from tests.test_recognition_fragmentation_review import seeded, Plan, Catalogue, command, main, read
    config,_=seeded(tmp_path,[[1.,0.],[.8,.6],[.6,.8],[0.,1.]])
    plan=Plan()
    plan.add_members(['900','901','902'])
    plan.add_members(['903'])
    draft,output=tmp_path/'draft.json',tmp_path/'review.zip'
    plan.save(draft,Catalogue(config).context)
    before=config.database.read_bytes()
    assert main(command(config,output)+['--draft',str(draft)])==0
    pairs=read(output)['pairs']
    assert pairs and all(r['face_experiments']['mode']=='review_only' for r in pairs)
    for r in pairs:
        trial=r['face_experiments']
        assert len(trial['stages'])==2
        if r['relation']=='different_group_control':
            assert not trial.get('weighted_nomination')
    assert config.database.read_bytes()==before

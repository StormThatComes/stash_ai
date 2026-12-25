from itertools import permutations
import json
from types import SimpleNamespace
import numpy as np
from stash_ai.recognition.body_validation import paired, validate, witnesses
from stash_ai.recognition.body_evidence_order import order
from stash_ai.recognition.database import FaceDatabase
from stash_ai.recognition.offline_evaluation import evaluate
from stash_ai.recognition.scanning import scan_identity
from stash_ai.recognition.models import namespace
from tests.test_recognition_body_identity import configuration, scene


def test_purged_thresholds_do_not_learn_from_held_owner():
    def row(tp,fp):
        return dict(true_pairs=tp,false_pairs=fp,assigned=tp+fp)
    samples = {'a':dict(baseline=row(12,0),high=row(0,5)),
               'b':dict(baseline=row(20,0),high=row(0,6)),
               'c':dict(baseline=row(4,1),high=row(3,0))}
    people = {'a':{'p'},'b':{'p','q'},'c':{'z'}}
    result = validate(samples, people, 0)
    assert result['folds'][0]['chosen'] == 'high'
    assert result['histogram'] == {'high':2, 'baseline':1}
    assert result['held_out']['false_pairs'] == 12
    assert validate({'a':samples['a']}, people, 0)['no_recommendation'] == 1
    assert paired({'a':.9,'b':.85},'a',.6,.02) == ('correct','wrong')
    assert paired({'a':.9,'b':.9},'a',.6,0) == ('abstain','wrong')


def test_body_order_permutations_and_copies(tmp_path):
    c = configuration(tmp_path)
    settings = c.data['sapiensid']['identities']
    rows = [dict(id=str(i),cue=i//2,seconds=i//2,scan='s',geometry=json.dumps({'bounds':[i%2,0,3,5]}),
                 quality=json.dumps({'quality':dict(keypoints=10,sharpness=100,pixel_digest=str(i),view_shot=i//2)}),
                 embedding=bytes([i]),_vector=np.eye(2)[i%2]) for i in range(4)]
    guard = SimpleNamespace(allows=lambda *_: True)
    scores = SimpleNamespace(face_similarity=lambda x,y:float(x @ y))
    for ids in permutations('abcd'):
        sample = sorted([dict(r,id=k) for r,k in zip(rows,ids)],key=lambda r:r['id'])
        actual = order(sample,settings,scores,guard,{})
        assert [r['embedding'][0] for r in actual] == [0,2,1,3]
    decisions = {}
    assert order([rows[0],dict(rows[0],id='copy')],settings,scores,guard,decisions) == []
    assert len(decisions) == 2
    _, stats = witnesses([rows[0],dict(rows[0],cue=1,id='copy'),rows[2]],settings)
    assert stats['independent'] == 2 and stats['two_shots']


def test_extra_evaluation_is_isolated_and_frozen(tmp_path):
    c = configuration(tmp_path)
    c.data['sapiensid']['identities'].update(body_first_matching=True)
    with FaceDatabase(c.database) as state:
        db=state.connection
        _,ids=scene(db,c,vectors=[[1,0]]*5)
        ns=namespace(c)
        db.execute('UPDATE scans SET namespace=?,policy_sha=?',(ns,scan_identity(c,ns)))
        db.commit()
    before = c.database.read_bytes()
    report=evaluate(c,dict.fromkeys(ids,'a'),batch_sizes=(0,),gallery_audit=True,body_holdout=0,
                    stable_body_order=True)
    assert report['gallery_audit']['query_results']['body_all'] == {'correct/empty':3}
    assert report['body_holdout']['no_recommendation'] == 1
    assert len(report['body_holdout']['search_only']) == 10
    assert before == c.database.read_bytes()
    assert '_audit_evidence_order' not in c.data['sapiensid']['identities']


def test_cross_profile_rekey_is_private(tmp_path):
    from benchmarks.recognition_body_order import inventory,trial
    from stash_ai.recognition.body_observations import contract
    c = configuration(tmp_path)
    with FaceDatabase(c.database) as state:
        db=state.connection
        _,ids=scene(db,c)
        ns=namespace(c)
        db.execute('UPDATE scans SET namespace=?,policy_sha=?',(ns,scan_identity(c,ns)))
        db.execute('UPDATE body_observations SET geometry=? WHERE contract=?',
                   ('{"bounds":[0,0,50,100]}',contract(c)))
        db.commit()
        truth = dict.fromkeys(ids,'a')
        index = inventory(db,c,None,truth)
        donor = dict(zip(index[2],reversed(ids)))
        a = trial(db,c,truth,index,index[2],True)
        b = trial(db,c,truth,index,donor,True)
        assert a == b
        assert dict(db.execute('SELECT id,cue FROM body_observations'))==dict(zip(ids,range(3)))

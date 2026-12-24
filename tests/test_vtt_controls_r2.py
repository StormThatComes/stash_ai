from zipfile import ZipFile
from types import SimpleNamespace
import json
from benchmarks import fixed_controls as fixed, builder_controls as controls
from benchmarks.stable_face_review import queue, PROFILES
from stash_ai.recognition import final_owner_review as final
from stash_ai.recognition.probe_redirects import normalized


def test_independent_spatial_and_count_maxima(monkeypatch):
    monkeypatch.setattr(final,'spatial',lambda face,pose:face)
    data = ({0:[('a','aligned'),('b','separate')]},{('p','a'):range(2),('p','b'):range(20)})
    proof=final.assess(data,0,'p',{})
    assert proof['cues']==2 and proof['max_peer_cues']==20 and proof['spatial']=='aligned'


def test_redirect_only_collapses_the_displayed_vote():
    probe=dict(status='changed', full=dict(owner='old'),masked=dict(owner='new'))
    projected=normalized(probe,{'old':'new'})
    assert projected['resolved_status']=='same' and probe['full']['owner']=='old'
    assert not final.joint_warning('joint_body_claim',projected,probe)
    assert final.joint_warning('joint_body_claim',probe,probe)


def test_controlled_edges_and_competition_failures_remain_distinct():
    def pair(a,b,comp,locks):
        return dict(groups=[19,19],people=[a,b],relation='same_person_goal',face_experiments=dict(
            competition=comp,blocking=locks,cohort_stability={p:dict(supported=True) for p in PROFILES}))
    report=queue([pair('a','b',['supported']*2,[]),
                  pair('a','c',['competition_unavailable','below_gate'],['face_contradiction']),
                  pair('b','c',['supported','competition_unavailable'],['face_contradiction'])])
    group,=report['group_review']
    assert group['clear_edges']==1 and group['supported_edges']==3
    assert group['clear_subsets'][0]['people']==('a','b')
    assert report['queue'][0]['retry_directions']==[1]
    assert report['queue'][1]['competition_review']['failed_directions']==[1]
    assert not report['queue'][1]['retry_directions']


def test_shifted_source_is_unique_and_kim_transfer_is_symmetric(tmp_path):
    def archive(name,offset,kim,dup=False):
        rows=[dict(scene='1',kind='body',cue=i+offset,id=str(i),member='p',seconds=i+1,
                   quality=dict(kim=kim if not i else .3),
                   control=dict(frame=f'{i}-{offset}',source_frame=f's{i}',detector=[1,2,3,4])) for i in [0,1]]
        if dup:
            rows.append(dict(rows[0],id='extra',cue=99))
        goals=dict(groups=[dict(index=1,members=[dict(identity='p')])],
                   observation_exclusions=[dict(group=1,physical_sample=['0'])],
                   splits=[dict(different_people=['0','1'])])
        path=tmp_path/name
        with ZipFile(path,'w') as archive:
            archive.writestr('goals.json',json.dumps(goals))
            archive.writestr('observations.jsonl',''.join(json.dumps(r)+'\n' for r in rows))
        return path
    a,b,c,d=archive('a',0,None),archive('b',4,None),archive('c',1,.3),archive('d',2,None,True)
    frozen=controls.freeze_builder(a)
    results=[controls.evaluate_builder(frozen,p) for p in (a,b,c,d)]
    assert [r['controls'][0]['outcome'] for r in results]==['violation','violation','unscored','unscored']
    assert controls.transitions(results[0],results[2])['matrix']['observation_exclusions']=={'violation_to_unscored':1}
    assert results[2]['measurement_availability']=={'gained':1}
    assert controls.evaluate_builder(controls.freeze_builder(c),b)['measurement_availability']=={'lost':1}
    assert fixed.evaluate(fixed.freeze(a),b)['counts']=={'collision':1}
    assert fixed.evaluate(fixed.freeze(a),d)['counts']=={'unscored':1}

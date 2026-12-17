import json
from zipfile import ZipFile

from benchmarks.builder_review import compare
from stash_ai.recognition.builder_review import review
from stash_ai.recognition.goal_builder_catalogue import Catalogue
from stash_ai.recognition.goal_builder_plan import Group
from stash_ai.recognition.database import FaceDatabase
from tests.test_recognition_observation_exclusions import linked_fixture


def test_audit_and_duplicates_do_not_modify_the_plan(tmp_path):
    cfg,faces,bodies,people=linked_fixture(tmp_path)
    vote=dict(owner=people[1],margin=.15,score=.29)
    with FaceDatabase(cfg.database) as state, state.connection as db:
        db.execute('UPDATE body_members SET proof=? WHERE observation=?',
                   (json.dumps({'owner_probe':{'full':vote,'masked':vote}}),bodies[0][0]))
        db.execute('UPDATE observations SET cue=1 WHERE id=?',(faces[2],))
    group=Group(['900'],exclude=[faces[0]])
    rows=review(Catalogue(cfg),group)
    assert any(r[5]==bodies[0][0] and r[6] and 'outside group' in r[7] for r in rows)
    assert {r[5] for r in rows if r[4]=='face' and 'Multiple faces' in r[7]}==set(faces[1:3])
    assert group.exclude==[faces[0]]


def test_fixed_cohort_preserves_switches_and_drops_changed_measurements(tmp_path):
    def write(path, members, changed):
        with ZipFile(path,'w') as archive:
            groups=[dict(index=i,members=[dict(identity=k)]) for i,k in enumerate(sorted(set(members)))]
            archive.writestr('goals.json',json.dumps(dict(groups=groups,observation_exclusions=[])))
            rows=[dict(id=str(n),kind='body',member=owner,cue=n,seconds=n,scene='a',
                       quality=dict(width=10,height=10,kim=changed if n==3 else 1))
                  for n,owner in enumerate(members)]
            archive.writestr('observations.jsonl','\n'.join(map(json.dumps,rows)))
        return path
    result=compare(write(tmp_path/'a.zip','aaaa',1),write(tmp_path/'b.zip','xxxy',2))
    assert result['matched']==3 and not result['warnings']
    result=compare(tmp_path/'a.zip',write(tmp_path/'c.zip','xxxy',1))
    assert result['before_excess']==0 and result['after_excess']==1
    assert result['warnings'][0]['reasons']==['group_changed']


def test_only_verified_applied_probe_aliases_can_clear_a_warning():
    from stash_ai.recognition.probe_redirects import normalized, redirects
    from stash_ai.recognition.builder_review import probe_warning
    def merge(a,b):
        return dict(status='applied',outcome='merge',people=[a,b],applied_to=b)
    first, second = merge('a','b'), merge('b','c')
    history = dict(status='recorded', truncated=False, components=[first,second])
    vote = dict(owner='a', score=.4, margin=.1)
    probe = dict(full=vote,masked=vote)
    projected = normalized(probe, redirects(history))
    assert probe_warning(probe,'c',{'c'}) == 'Both votes outside group'
    assert not probe_warning(projected,'c',{'c'})
    assert not probe_warning(projected,'d',{'c','d'})
    assert probe_warning(projected,'d',{'d'})
    assert vote['owner'] == 'a' and projected['masked']['owner'] == 'c'
    for bad in (dict(history,truncated=True), dict(history,status='different_policy'),
                dict(history,components=[dict(first,status='blocked')]),
                dict(history,components=[first,second,merge('b','d')]),
                dict(history,components=[first,second,merge('c','a')])):
        assert 'a' not in redirects(bad)

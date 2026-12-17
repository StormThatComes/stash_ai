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

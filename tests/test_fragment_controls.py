from stash_ai.recognition.goal_builder_catalogue import Catalogue
from stash_ai.recognition.goal_builder_plan import Group
from stash_ai.recognition.group_interventions import run
from tests.test_recognition_observation_exclusions import face_fixture
from benchmarks.builder_cohort import breakdown
from benchmarks.review_holdout import exclusions, split_gate
from zipfile import ZipFile
import json


def test_private_replay_does_not_change_source(tmp_path):
    cfg, _, _, _ = face_fixture(tmp_path)
    before = cfg.database.read_bytes()
    report = run(Catalogue(cfg),Group(['900']))
    assert len(report['trials']) == 4
    assert report['trials']['baseline']['group']['assigned']
    assert cfg.database.read_bytes() == before


def test_region_excludes_divided_cue_and_keeps_delta():
    rows = [(dict(group=1,scene=scene,cue=0,member='A',kind='face',strict=True),
             dict(member=p,strict=True)) for scene,p in zip('aab','abb')]
    d = breakdown(rows)
    assert d['cue']['samples'] == 1
    assert d['strict']['cross_scene']['delta'] == -1
    assert d['face']['within_scene']['lost'] == 1


def test_symmetric_controls_and_no_credit_for_missing(tmp_path):
    def make(name, owner):
        path = tmp_path / name
        rows = [dict(id=str(n),scene='1',kind='face',member=p,seconds=n,cue=n,
                     quality=dict(pixels=100,kim=1)) for n,p in enumerate(['a','b','a','b',owner])]
        with ZipFile(path,'w') as archive:
            groups = [dict(index=i,members=[dict(identity=p)]) for i,p in enumerate('ab')]
            archive.writestr('goals.json',json.dumps(dict(groups=groups,splits=[dict(different_people=['1','4'])],
                observation_exclusions=[dict(group=0,physical_sample=['4'])])))
            archive.writestr('observations.jsonl','\n'.join(map(json.dumps,rows)))
        return path
    a,b,c = make('a','a'),make('b','b'),make('c',None)
    assert exclusions(a,b)['corrected'] == 1
    assert exclusions(a,c)['after']=={'unassigned':1}
    assert exclusions(a,b)['before']==exclusions(b,a)['after']
    assert not split_gate(a,b)['passed']

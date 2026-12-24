from benchmarks.stable_face_review import PROFILES, queue
from stash_ai.recognition.fragmentation_audit import veto
from stash_ai.recognition.database import FaceDatabase
from tests.test_recognition_fragmentation_review import seeded


def test_shot_removes_all_references_on_both_sides_without_double_counting(tmp_path):
    cfg, people = seeded(tmp_path, [[1.,0.], [0.,1.]])
    with FaceDatabase(cfg.database) as state:
        db = state.connection
        sides = [dict.fromkeys([r[0] for r in db.execute('SELECT observation FROM members WHERE person=?',(p,))],
                               'strict') for p in people]
        db.execute("UPDATE observations SET quality=json_set(quality,'$.view_shot',0)")
        db.execute("UPDATE observations SET quality=json_set(quality,'$.view_shot',1) WHERE id=?",
                   (next(iter(sides[0])),))
        report = veto(db, sides, .5, 9)
        assert any(r['violations']==3 and r['comparisons']==3 for r in report['omit_shot'])
        assert any(not r['assessable'] for r in report['omit_shot'])
        assert len(report['omit_endpoint'])==2 and report['violations']==9
        ids = list(sides[0])
        result = veto(db, [dict.fromkeys(ids[:2],'strict'),dict.fromkeys(ids[1:],'strict')], 1.1, 4)
        assert result['omit_shot'][0]['comparisons']==0
        assert result['omit_shot'][0]['violations']==0


def test_four_profile_queue_keeps_physical_veto_controls_and_missing_measurements():
    def pair(g, n=4, control=False, physical=False):
        trial = dict(blocking=['face_contradiction'], competition=['supported','competition'],
                     cohort_stability={p:dict(supported=i<n) for i,p in enumerate(PROFILES)})
        return dict(groups=[g,g], people=['a','b'], face_experiments=trial,
                    hybrid=dict(face_veto=dict(weakest=dict(score=.12), omit_endpoint=[dict(violations=0)])),
                    confirmed_views=dict(cooccurring=physical),
                    relation='different_group_control' if control else 'same_person_goal')
    missing = pair(7)
    missing['face_experiments']['cohort_stability']['reverse'] = dict(status='budget')
    result = queue([pair(1,control=True), pair(2,physical=True), pair(3,3), pair(4), pair(5),missing], [5])
    assert [r['status'] for r in result['queue']] == [
        'stable','stable','partial','unmeasured','physical_veto','control']
    assert result['queue'][0]['groups']==[5,5]
    assert result['queue'][0]['conflicts']['hybrid']['omit_shot'] is None
    assert result['totals']['same_person_goal']['measured']==4
    assert result['mode']=='review_only'

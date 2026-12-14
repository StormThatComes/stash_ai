from stash_ai.recognition.fragmentation_audit import conflicts, restrictions, stage, veto
from stash_ai.recognition.database import FaceDatabase
from tests.test_recognition_fragmentation_review import seeded, Plan, Catalogue, read, export


def test_component_checks_full_membership_and_cast():
    labels = dict(groups=[dict(index=1, members=[dict(identity='a')])], splits=[dict(identity='b')],
                  complete_cast=[dict(scene='3', maximum=1)], scene_exclusions=[dict(group=1, scene='3')])
    plan = dict(people=['a','b'], outcome='merge')
    projection = dict(conflicts(dict(views=[plan]), labels, [dict(scene='3', identities=dict(a={}, b={}, c={}))]))
    assert set(plan['review_flags']) == {'outside_goals', 'split_member', 'excluded_scene'}
    assert projection['views'][0]['projected'] == 2 and projection['views'][0]['over_limit']
    labelled = dict(observation_exclusions=[dict(group=1,physical_sample=['a'])])
    assert restrictions(labelled, 1)[0] == {'a'} and not restrictions(labelled, 2)[0]
    assert restrictions(dict(physical_pairs=[dict(face='a',body='b')],
        observation_exclusions=[dict(physical_sample=['a'])]))[0] == {'a','b'}


def test_veto_and_stage_accounting(tmp_path):
    cfg, people = seeded(tmp_path, [[1.,0.], [0.,1.]])
    with FaceDatabase(cfg.database) as state:
        db = state.connection
        sides = [dict.fromkeys([r[0] for r in db.execute('SELECT observation FROM members WHERE person=?', (p,))],
                               'strict') for p in people]
        assert not veto(db, sides, .5, 1)['complete']
        result = veto(db, sides, .5, 100)
        assert result['violations'] == 9 and result['violating_cues'] == [3,3]
        assert result['weakest']['score'] == 0
    plan = Plan()
    g = plan.add_members(['900','901'])
    plan.label(g, 'exclude', [next(iter(sides[0]))])
    export(cfg, Catalogue(cfg).context, plan, tmp_path/'r.zip')
    data = read(tmp_path/'r.zip')
    pair = data['pairs'][0]['strict_core']
    assert sorted(pair['after_exclusions']['support']) == [2,3]
    assert pair['stage'] == stage(pair) == 'pair_blocked'
    assert data['summary']['pairs']['same_person_goal']['strict_core.stage.pair_blocked'] == 1

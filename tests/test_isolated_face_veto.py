from copy import deepcopy
from stash_ai.recognition.isolated_face_veto import Support, simulate


def test_disjoint_cues_pixels_and_retained_authorities():
    s = Support(.5)
    def witness(i, pixel=None, origin='strict'):
        return dict(id=str(i),origin=origin), (('cue',i),('pixel',pixel or i))
    s.add(.8,witness(1),witness(2))
    s.add(.8,witness(3,1),witness(4))
    s.add(.8,witness(3),witness(4,origin='historical'))
    s.add(.4,witness(3),witness(4))
    assert len(s.pairs)==1
    s.add(.8,witness(3),witness(4))
    s.add(.8,witness(5),witness(6))
    assert len(s.retained('1'))==2 and len(s.retained('2'))==2


def test_replay_needs_both_modalities_and_cannot_replace_the_live_veto():
    drop = dict(violations=0,comparisons=6,side=1,excluded='weak',retained_matches=[{},{}])
    proof = dict(face_veto=dict(complete=True,violations=2,omit_endpoint=[drop]),
                 blockers=['face_contradiction'],min_support=2,support=[3,3],
                 match_margin=.2,cohesion_margin=.1)
    original = deepcopy(proof)
    assert simulate('body_global',proof)[0]['eligible_for_replay']
    assert proof == original
    assert not simulate('body_global',proof,copresent=True)[0]['eligible_for_replay']
    assert not simulate('body_global',proof,protected=True)[0]['eligible_for_replay']
    assert not simulate('hybrid',dict(proof,body=dict(margin=-.01)))[0]['eligible_for_replay']
    for changes in (dict(component_blockers=['rival']),dict(support=[1,3]),dict(match_margin=-.01)):
        assert not simulate('body_global',dict(proof,**changes))[0]['eligible_for_replay']
    drop['retained_matches'].pop()
    assert not simulate('body_global',proof)[0]['eligible_for_replay']
    drop['violations']=1
    assert not simulate('body_global',proof)


def test_measured_outlier_is_report_only_and_controls_stay_protected(tmp_path):
    import numpy as np
    from stash_ai.recognition.database import FaceDatabase
    from stash_ai.recognition.fragmentation_audit import veto
    from tests.test_recognition_merge_report import seeded

    config, people = seeded(tmp_path, [[1., 0.], [1., 0.]])
    with FaceDatabase(config.database) as state:
        db = state.connection
        sides = [dict.fromkeys([r[0] for r in db.execute(
            'SELECT observation FROM members WHERE person=?', (p,))], 'strict') for p in people]
        outlier = next(iter(sides[1]))
        db.execute('UPDATE observations SET embedding=? WHERE id=?', (np.array([-1., 0.], '<f4').tobytes(), outlier))
        proof = dict(face_veto=veto(db, sides, 0., 9, match_threshold=.9),
                     support=[3, 3], blockers=['face_contradiction'], body=dict(margin=.1))
        assert proof['face_veto']['violations'] == 3
        trial, = simulate('hybrid', proof)
        assert trial['eligible_for_replay'] and trial['side'] == 1
        control, = simulate('hybrid', proof, control=True)
        assert control['passes_evidence_checks'] and not control['eligible_for_replay']
        assert control['blockers'] == ['different_group_control']
        assert veto(db, sides, 0., 9)['violations'] == 3


def test_replay_preserves_history_and_competition_without_changing_live_veto(tmp_path):
    from stash_ai.recognition.database import FaceDatabase
    from stash_ai.recognition.isolated_face_veto import competition, replay
    from tests.test_recognition_merge_report import seeded

    config, people = seeded(tmp_path, [[1.,0.], [1.,0.]])
    pair = tuple(people)
    blocker = ['face_contradiction']
    row = dict(blockers=blocker, missing_original_cores=[[],[]])
    rivals = {people[0]:dict(rival='outside',score=.89)}
    with FaceDatabase(config.database) as state:
        db = state.connection
        before = db.total_changes
        def run(score, origin='strict', source='current'):
            review = competition(dict(veto_rivals=rivals),pair,row)
            candidate = dict(score=score,ambiguity_margin=.02,veto_review=review,
                blockers=blocker, single_veto_trials=[dict(side=0,blockers=[])],
                face_veto=dict(weakest=dict(witnesses=[dict(origin=origin,source_state=source)])))
            replay(db,pair,candidate)
            assert candidate['blockers']==['face_contradiction']
            assert 'outside' not in str(review)
            return candidate['single_veto_trials'][0]['frozen_replay']
        assert run(.90)['blockers'] == ['competing_owner']
        assert run(.95)['passes'] and run(.95)['diagnostic_only']
        assert run(.95, 'historical')['blockers'] == ['historical_guard']
        assert run(.95, source='different_owner')['blockers'] == ['source_different_owner']
        row['missing_original_cores'] = [['missing'],[]]
        assert run(.95)['blockers'] == ['incomplete_history']
        assert db.total_changes == before


def test_veto_competition_includes_outsiders_without_changing_hybrid_plan(monkeypatch):
    from types import SimpleNamespace
    from stash_ai.recognition.config import defaults
    from stash_ai.recognition.hybrid_evidence import plan
    from tests.test_recognition_hybrid_evidence import identity
    monkeypatch.setattr('stash_ai.recognition.global_views._cooccurs',lambda *a:False)
    cfg = SimpleNamespace(data=defaults())
    bank = [identity('a'),identity('b',2),identity('other',.1)]
    before = plan(None,cfg,bank,focus=['a','b'])
    after = plan(None,cfg,bank,focus=['a','b'],trace_modes=True)
    rivals = after.pop('veto_rivals')
    assert before == after
    assert rivals['a']['rival'] == 'other'

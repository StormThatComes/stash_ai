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

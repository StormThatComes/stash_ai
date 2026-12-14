import numpy as np
from stash_ai.recognition.hybrid_sources import gap, original_body, modes, mode_review
from stash_ai.recognition.database import FaceDatabase
from stash_ai.recognition.person_signal import contract
from tests.test_recognition_observation_exclusions import linked_fixture


def test_restore_only_unambiguous_active_owned_cue(tmp_path):
    cfg, faces, bodies, owners = linked_fixture(tmp_path)
    with FaceDatabase(cfg.database) as state:
        db = state.connection
        face = faces[0]
        assert gap(db,contract(cfg),owners[0],face)['reason']=='projection_missing'
        assert gap(db,contract(cfg),owners[1],face)['reason']=='different_owner'
        assert gap(db,contract(cfg),owners[0],'lost')['reason']=='missing_observation'
        assert len(original_body(db,cfg,face,owners[0]))==16384
        assert original_body(db,cfg,face,owners[1]) is None
        db.execute("UPDATE body_members SET proof=json_set(proof,'$.contact_correction.original_face',?) "
                   "WHERE observation=?", (face,bodies[0][0]))
        assert original_body(db,cfg,face,owners[0]) is None
        db.execute('DELETE FROM body_cues')
        assert original_body(db,cfg,faces[1],owners[0]) is None


def test_rare_mode_is_not_a_confirmed_or_contradictory_mode():
    def row(i, direction):
        v = np.zeros(4096, dtype='<f4')
        v[0] = direction
        return dict(id=str(i), scene='1', scan='s', cue=i, seconds=i, embedding=v.tobytes(),quality='{}')
    settings = dict(min_support=2,person_threshold=.9)
    a = modes([row(0,1),row(1,-1),row(2,-1)],settings)
    b = modes([row(3,1),row(4,1)],settings)
    review = mode_review(a,b,settings)
    assert [r['state'] for r in review[0]] == ['rare_compatible','contradictory']
    assert review[0][0]['support']==1

import json
import pytest
from stash_ai.recognition.singleton_challenge import challenge
from tests.helpers.recognition import FACE
from tests.test_contact_body_claims import body


@pytest.mark.parametrize('points,support,retry,challenge_expected', [
    (2,1,True,True),(1,1,True,False),(2,2,True,False),(2,1,False,False)])
def test_singleton_requires_independent_head_mismatch(points,support,retry,challenge_expected):
    witness=body('w',0,200,'A')
    pose=json.loads(witness['geometry'])
    pose['keypoints'][:points]=[[200,16],[205,11]][:points]
    witness.update(geometry=json.dumps(pose),linked_geometry=json.dumps(FACE.row))
    proof=dict(reason='ambiguous_or_insufficient_face_body_bank',failed_checks=['margin'],
               rival_evidence=dict(owner_admissible=False,independent_support=support,
                                   would_pass_margin=retry,witness='w'))
    d=dict(w=dict(role='anchor',status='accepted',reason='measured_face_association'),
           q=dict(reason='anonymous_body_track',previous_attempts=[proof]))
    challenge([witness],d,.25)
    assert bool(d['w'].get('view_exclusion'))==challenge_expected


def test_replay_never_modifies_original_database(tmp_path):
    from zipfile import ZipFile
    from benchmarks.replay_body_exclusions import trial, key, obs, FaceDatabase, rebuild
    from tests.test_recognition_body_identity import configuration, scene
    c=configuration(tmp_path)
    with FaceDatabase(c.database) as state:
        item,ids=scene(state.connection,c)
        state.connection.commit()
        rebuild(state,[item],c,{item['scan']:[]})
    before=c.database.read_bytes()
    path=tmp_path/'report.zip'
    with ZipFile(path,'w') as archive:
        archive.writestr('goals.json',json.dumps(dict(observation_exclusions=[dict(requested=[obs(ids[0])])])))
        archive.writestr('scenes.json',json.dumps([{'scan':key('s',item['scan'])}]))
    assert trial(c,path)['excluded']==1
    assert before==c.database.read_bytes()

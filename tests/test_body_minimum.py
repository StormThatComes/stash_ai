import json
from zipfile import ZipFile
import numpy as np
from benchmarks.replay_body_minimum import run,key,obs,assess
from stash_ai.recognition.database import FaceDatabase,encoded
from stash_ai.recognition.body_identity import Scores
from tests.helpers.recognition import FACE
from tests.test_recognition_body_identity import configuration,scene
from tests.test_contact_body_claims import body


def test_minimum_replay_keeps_a_consistent_witness(tmp_path):
    c=configuration(tmp_path)
    c.data['clustering']['max_anchor_pose_deviation']=None
    with FaceDatabase(c.database) as state:
        db=state.connection
        vectors=[[np.cos(a),np.sin(a)] for a in np.deg2rad([0,0,0,0,-27,20])]
        selected,ids=scene(db,c,vectors=vectors)
        db.execute("INSERT INTO people VALUES ('owner','scope','ns',1,NULL,'token')")
        for cue,oid in enumerate(ids[:-1]):
            face='face'+str(cue)
            db.execute("INSERT INTO observations VALUES (?,?,?,?,'vtt',?,?,'{}',NULL,2,?,NULL)",
                       (face,selected['scan'],cue,cue,encoded(FACE.box),encoded(FACE.row),
                        np.asarray([1,0],dtype='<f4').tobytes()))
            db.execute("INSERT INTO members VALUES (?,'owner')",(face,))
            db.execute("UPDATE body_observations SET face=?,quality=json_set(quality,'$.quality.view_shot',?) WHERE id=?",
                       (face,cue,oid))
        db.commit()
    with ZipFile(tmp_path/'a.zip','w') as archive:
        archive.writestr('scenes.json',json.dumps([{'scan':key('s',selected['scan'])}]))
    before=c.database.read_bytes()
    [report]=run(c,tmp_path/'a.zip')
    [trial]=report['trials']
    assert trial['witness']==obs(ids[4]) and trial['recovered_cues']==[5]
    assert trial['eligible_cues']==[] and trial['checks'][0]['stable']
    assert before==c.database.read_bytes()


def test_independent_contradiction_and_three_shots_required(tmp_path):
    c=configuration(tmp_path)
    rows=[body(str(i),i,50,view_shot=i) for i in range(5)]
    settings=c.data['sapiensid']['identities']
    rows[0]=body('0',0,50,foreground_probe={'status':'rival'})
    assert assess(rows[-1],rows[0],rows[:-1],Scores(c),settings)['eligible']
    rows[1]=body('1',1,50,view_shot=2)
    assert not assess(rows[-1],rows[0],rows[:-1],Scores(c),settings)['eligible']

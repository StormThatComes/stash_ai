from stash_ai.recognition.hybrid_sources import equivalent
from stash_ai.recognition.database import FaceDatabase
from stash_ai.recognition.person_signal import contract
from tests.test_recognition_observation_exclusions import linked_fixture


def test_rebinding_requires_exact_unique_current_source_and_owner(tmp_path):
    cfg, faces, _, owners = linked_fixture(tmp_path)
    with FaceDatabase(cfg.database) as state:
        db = state.connection
        old = faces[0]
        prior = db.execute('SELECT s.* FROM observations o JOIN scans s ON s.id=o.scan WHERE o.id=?',(old,)).fetchone()
        def find():
            return equivalent(db,old,owners[0],prior['scope'],prior['namespace'],contract(cfg),'1')
        assert find() is None
        db.execute("""INSERT INTO scans SELECT 'fresh',scope,scene,namespace,input_sha,'new',manifest,
                   coverage,total,cursor,status FROM scans WHERE id=?""",(prior['id'],))
        def add(key):
            db.execute("""INSERT INTO observations SELECT ?,'fresh',cue,seconds,source,rect,geometry,
                       quality,rejected,dimensions,embedding,crop FROM observations WHERE id=?""",(key,old))
            db.execute('INSERT INTO members VALUES (?,?)',(key,owners[0]))
        add('one')
        assert find()['id']=='one'
        db.execute("UPDATE members SET person=? WHERE observation='one'",(owners[1],))
        assert find() is None
        db.execute("UPDATE members SET person=? WHERE observation='one'",(owners[0],))
        db.execute("UPDATE scans SET input_sha='other' WHERE id='fresh'")
        assert find() is None
        db.execute("UPDATE scans SET input_sha=? WHERE id='fresh'",(prior['input_sha'],))
        add('two')
        assert find() is None

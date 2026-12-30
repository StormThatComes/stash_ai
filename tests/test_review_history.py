import json
from zipfile import ZipFile

from stash_ai.recognition.database import FaceDatabase
from stash_ai.recognition.fragmentation_records import obs, person, key
from stash_ai.recognition.review_history import recording, phase, History
from tests.test_extended_review import Catalogue, example, export


def test_new_recording_exports_stages_and_full_medoids(tmp_path):
    cfg, plan = example(tmp_path)
    with FaceDatabase(cfg.database) as state:
        db=state.connection
        selected=[dict(scan=s,scene=k) for s,k in db.execute('SELECT id,scene FROM scans')]
        run=state.start_run('scope',[],{})
        with recording(True,state,run,selected,cfg):
            target=db.execute('SELECT id FROM people LIMIT 1').fetchone()[0]
            proof=dict(identity=target,medoids=[str(i) for i in range(25)],frozen=True)
            db.execute("UPDATE candidates SET payload=json_set(payload,'$.final_recovery',json(?))",(json.dumps(proof),))
            phase('face_recovery',db)
        state.progress(run,'rebuild',dict(selection=selected))
        db.commit()
    dest=tmp_path/'history.zip'
    export(cfg,Catalogue(cfg).context, plan,dest,mode='extended')
    with ZipFile(dest) as z:
        records=list(map(json.loads,z.open('decisions.jsonl')))
        assert [x['stage'] for x in records if x['kind']=='checkpoint' and x['scene']=='1']==[
            'input','face_recovery','final']
        claim=next(r for r in records if r['kind']=='current')['routes']['final_recovery']
        change=next(x for x in records if x.get('stage')=='face_recovery')['evidence_changes'][0]
        assert [x['observation'] for x in change['routes']['final_recovery']['references']]==[obs(str(i)) for i in range(25)]
        assert not next(x for x in records if x.get('stage')=='final')['evidence_changes']
        assert claim['candidate']==person(target)
        assert claim['medoids']==[obs(str(i)) for i in range(25)]
        assert target.encode() not in z.read('decisions.jsonl')


def test_small_trace_marks_truncation_without_partial_checkpoint(tmp_path):
    cfg, _=example(tmp_path)
    with FaceDatabase(cfg.database) as state:
        db=state.connection
        trace=History([dict(scan=db.execute('SELECT id FROM scans LIMIT 1').fetchone()[0])],64)
        with trace.track(db):
            pass
    assert trace.truncated and not trace.stages


def test_real_replay_omissions_and_trace(tmp_path):
    from benchmarks.replay_fragmentation import run
    cfg, plan = example(tmp_path)
    dest=tmp_path/'replay.zip'
    export(cfg,Catalogue(cfg).context, plan,dest,mode='replay')
    result=run(dest,omit=['global_view_merge','hybrid'],timeline=True)
    assert [s['stage'] for s in result['history']][0]=='input'
    assert {'local_faces','recovered_faces','before_body','final'} <= {s['stage'] for s in result['history']}
    assert result['baseline']['assigned']==12
    assert result['baseline']['groups']==4
    assert len(result['experiments'])==2


def test_real_run_with_trace_and_latest_export(tmp_path,monkeypatch):
    from tests.test_recognition_run import setup, execute, SimpleNamespace
    cfg,_,services,_=setup(tmp_path,monkeypatch)
    args=SimpleNamespace(scene_id=['1'],all_scenes=False,progress_style='off',review_trace=True)
    assert execute(args,cfg,services=services)==0
    dest=tmp_path/'latest.zip'
    export(cfg,Catalogue(cfg).context,None,dest,mode='extended')
    with ZipFile(dest) as z:
        records=list(map(json.loads,z.open('decisions.jsonl')))
    assert any(r.get('stage')=='local_faces' for r in records)
    assert any(r.get('stage')=='final' for r in records)

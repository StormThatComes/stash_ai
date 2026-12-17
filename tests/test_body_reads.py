import json
from stash_ai.recognition.body_reads import scans, recoverable
from stash_ai.recognition.body_identity import rebuild
from stash_ai.recognition.database import FaceDatabase
from stash_ai.recognition.profiling import profile
from tests.test_recognition_body_identity import configuration,scene


def test_read_profile_matches_warm_replay_and_contains_no_raw_identifiers(tmp_path):
    c=configuration(tmp_path)
    with FaceDatabase(c.database) as state:
        db=state.connection
        items=[scene(db,c,str(i))[0] for i in range(1,29)]
        db.commit()
        with profile(state,True):
            cold = rebuild(state,items,c,{})
        stats=state.last_rebuild_profile['body_reads']
        for item in items:
            assert item['scan'] not in json.dumps(stats)
        assert len(stats)==28
        assert all(r['rows']==3 and r['statements']==1 and r['copied_bytes']==4096*4
                   and min(r['execute_seconds'],r['fetch_seconds'],r['wait_estimate_seconds'],r['copy_seconds'])>=0
                   for r in stats.values())
        with profile(state,True):
            warm = rebuild(state,items,c,{})
        assert warm==cold and state.body_rebuild_mode=='warm'
        assert not state.last_rebuild_profile.get('body_reads')


def test_body_lookups_are_bounded_and_keep_request_order(tmp_path):
    c=configuration(tmp_path)
    with FaceDatabase(c.database) as state:
        db=state.connection
        first,ids=scene(db,c)
        second,_=scene(db,c,'2')
        db.execute("""INSERT INTO body_members VALUES (?,NULL,'auxiliary','withheld','policy','{"reason":"retry"}')""",
                   (ids[0],))
        selected=[second,first]*130
        queries=[]
        db.set_trace_callback(queries.append)
        assert [r['id'] for _,r in scans(db,selected)]==[i['scan'] for i in selected]
        assert list(recoverable(db,selected,{'retry'}))==[first]*130
        assert len([q for q in queries if q.startswith('SELECT')])==6


def test_parallel_vectors_fold_into_the_right_scene_without_changing_proofs(tmp_path,monkeypatch):
    from stash_ai.recognition.compute import compute_scope
    from stash_ai.recognition.body_scene_jobs import planned
    monkeypatch.setattr('stash_ai.recognition.compute.available_cpus',lambda:4)
    c=configuration(tmp_path)
    c.data['execution'].update(rebuild_workers=3,rebuild_cohort_backend='threads')
    with FaceDatabase(c.database) as state:
        items=[scene(state.connection,c,str(i))[0] for i in range(1,5)]
        expected=[r[2] for r in planned(state.connection,items,c,ids_only=True)]
        with profile(state,True),compute_scope(c):
            plans=list(planned(state.connection,items,c,ids_only=True))
        assert [r[2] for r in plans]==expected
        assert all('_copy_stats' not in r[0] for r in plans)
        stats=state.last_rebuild_profile['body_reads']
        assert len(stats)==4 and all(s['copied_bytes']==4096*4 for s in stats.values())

    # Exercise the portable profile boundary, including the coordinator's opaque scan keys.
    from types import SimpleNamespace
    from stash_ai.recognition.run_diagnostics import record, file_profile
    from stash_ai.recognition.fragmentation_records import key
    capture = SimpleNamespace()
    token = file_profile.set(capture)
    try:
        record(c, state, dict(counts={}, rejections={}, rebuild_profile=state.last_rebuild_profile))
    finally:
        file_profile.reset(token)
    exported = capture.run_diagnostics['rebuild_profile']
    assert set(exported['body_workers']) == {key('s', item['scan']) for item in items}
    for values in exported['body_workers'].values():
        assert values['worker_cpu_seconds'] >= 0
        assert values['worker_wall_seconds'] >= 0
        assert values['body_owner_audit_calls'] == 1
        assert 'wait_estimate_seconds' not in values
    assert all(item['scan'] not in json.dumps(exported['body_workers']) for item in items)

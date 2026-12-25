import sqlite3
from stash_ai.recognition import cold_payloads as cold, db_maintenance as maintenance, retention_plan


def test_last_reference_and_health_across_tables():
    db=sqlite3.connect(':memory:')
    db.executescript("""
        CREATE TABLE observations(id TEXT,crop BLOB);
        CREATE TABLE body_observations(id TEXT,crop BLOB);
        CREATE TABLE person_evidence(observation TEXT,contract TEXT,crop BLOB);
        CREATE TABLE body_quality_masks(observation TEXT, mask BLOB);
        CREATE TABLE retention_actions(table_name TEXT,id TEXT,contract TEXT,action TEXT);
        CREATE TABLE retention_scans(action TEXT,reason TEXT);
        CREATE TABLE retention_contracts(id TEXT);
    """+cold.SCHEMA)
    key=cold.put(db,b'Z'*1354)
    db.execute("INSERT INTO observations VALUES ('x',?)",(key,))
    db.execute("INSERT INTO person_evidence VALUES ('x','other',?)",(key,))
    db.execute("INSERT INTO retention_actions VALUES ('observations','x','','clear_crop')")
    assert retention_plan.summarize(db)['reclaimable_payload_bytes']==0
    db.execute("INSERT INTO retention_actions VALUES ('person_evidence','x','other','delete')")
    assert retention_plan.summarize(db)['released_shared_crop_bytes']==1354
    db.execute("UPDATE crop_payloads SET data=X'ff'")
    assert maintenance.crop_health(db,'references',1)['corrupt']==0
    assert maintenance.crop_health(db,'full',1)['corrupt']==1
    db.execute('DELETE FROM crop_payloads')
    report=maintenance.crop_health(db,'full',1)
    assert (report['checked'],report['missing'],report['truncated'])==(1,1,False)
    db.close()


def test_stratified_capacity_does_not_depend_on_crop_order(tmp_path):
    from tests.test_recognition_retention import settings,scans
    from stash_ai.recognition.database import FaceDatabase
    from stash_ai.recognition.capacity import estimate
    from stash_ai.recognition.body_observations import contract
    c=settings(tmp_path)
    with FaceDatabase(c.database) as state:
        scans(state,c)
        db=state.connection
        db.executemany('INSERT INTO body_observations VALUES (?,?,?,?,?,?,?,?,?,?,?)',
                       [(f'k{i}','s3',i//3 if i<600 else i,0.,contract(c),None,'{}','{}','test',None,
                         b'x'*1354 if i>=1000 else None) for i in range(1200)])
        for _ in range(2):
            x=estimate(db,c)['components']['bodies']
            assert x['sample_rows']==1000
            assert abs(x['mean_payload_bytes']['crop']-1354/6)<2
            db.execute('UPDATE body_observations SET cue=1200-cue')

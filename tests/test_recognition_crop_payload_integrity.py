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


def test_small_previews_do_not_rescan_all_person_crops_per_address():
    from contextlib import closing
    with closing(sqlite3.connect(':memory:')) as db:
        db.executescript("""
            CREATE TABLE observations(id TEXT PRIMARY KEY,crop BLOB);
            CREATE TABLE body_observations(id TEXT PRIMARY KEY,crop BLOB);
            CREATE TABLE person_evidence(observation TEXT,contract TEXT,crop BLOB,
                                         PRIMARY KEY(observation,contract));
            CREATE INDEX person_shared_crop ON person_evidence(crop) WHERE length(crop)<256;
            CREATE TABLE body_quality_masks(observation TEXT PRIMARY KEY,mask BLOB);
            CREATE TABLE retention_actions(table_name TEXT,id TEXT,contract TEXT,action TEXT,
                                           PRIMARY KEY(table_name,id,contract));
            CREATE TABLE retention_scans(action TEXT,reason TEXT);
            CREATE TABLE retention_contracts(id TEXT);
        """ + cold.SCHEMA)
        for i in range(120):
            key=cold.put(db,str(i).zfill(300).encode())
            db.execute("INSERT INTO observations VALUES (?,?)",(str(i),key))
            db.execute("INSERT INTO retention_actions VALUES ('observations',?,'','clear_crop')",(str(i),))
        db.executemany("INSERT INTO person_evidence VALUES (?,'e',?)",
                       ((str(i),cold.PREFIX+str(i).zfill(64).encode()) for i in range(15000)))
        # Count VM work rather than depending on timing or EXPLAIN wording.
        instructions = 0
        def budget():
            nonlocal instructions
            instructions += 1000
            return instructions>100000
        db.set_progress_handler(budget,1000)
        try:
            assert retention_plan.summarize(db)['released_shared_crop_bytes']==36000
            report=maintenance.crop_health(db,'references',3)
            assert report['checked']==3 and report['truncated'] and report['missing']==3
        finally:
            db.set_progress_handler(None,0)

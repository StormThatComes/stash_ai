"""Owner invalidation should visit the affected body origins only."""
import sqlite3

import pytest

from stash_ai.recognition.database import FaceDatabase, SCHEMA
from stash_ai.recognition.dependencies import version


@pytest.mark.parametrize('storage', ['fresh', 'existing', 'replay'])
def test_new_identity_cost_is_independent_of_unrelated_body_origins(tmp_path, storage):
    path = tmp_path / 'identities.db'
    if storage == 'existing':
        with FaceDatabase(path) as old:
            old.connection.execute('DROP INDEX IF EXISTS body_origins_person')
    if storage == 'replay':
        from contextlib import closing
        resource = closing(sqlite3.connect(':memory:'))
    else:
        resource = FaceDatabase(path)
    with resource as handle:
        if storage == 'replay':
            db = handle
            db.executescript(SCHEMA)
        else:
            db = handle.connection
        db.execute("INSERT INTO scans VALUES ('s','scope','1','ns','i','p','{}','{}',300,300,'complete')")
        db.execute("INSERT INTO people VALUES ('owner','scope','ns',0,NULL,'first')")
        db.executemany("INSERT INTO body_observations VALUES (?,'s',?,0,'contract',NULL,'{}','{}',NULL,NULL,NULL)",
                       ((str(i), i % 300) for i in range(1200)))
        db.executemany("INSERT INTO body_origins VALUES (?,'owner')", ((str(i),) for i in range(1200)))
        db.commit()
        scene = '["scope","ns","1"]'
        old = version(db, 'scene', scene)
        calls = []
        db.set_progress_handler(lambda: calls.append(1), 100)
        db.execute("INSERT INTO people VALUES ('new','scope','ns',1,NULL,'second')")
        db.set_progress_handler(None, 0)
        assert version(db, 'scene', scene) == old
        assert len(calls) < 50
        db.execute("UPDATE people SET token='replacement' WHERE id='owner'")
        assert version(db, 'scene', scene) > old
        db.rollback()
        assert version(db, 'scene', scene) == old

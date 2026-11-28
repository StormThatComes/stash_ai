import json
import sqlite3

import pytest

from stash_ai.recognition.database import FaceDatabase,SCHEMA_V13,APPLICATION_ID,encoded
from stash_ai.recognition.cold_payloads import put,get,pack_scene,collect
from stash_ai.recognition.decision_contexts import pack,unpack
from tests.test_recognition_retention import settings,scans


def test_v13_migration_preserves_inline_evidence_and_deduplicates_on_pack(tmp_path):
    config=settings(tmp_path)
    with sqlite3.connect(config.database) as db:
        db.executescript(SCHEMA_V13)
        db.execute('INSERT INTO metadata VALUES (?,?)',('installation','00000000-0000-0000-0000-000000000001'))
        db.execute(f'PRAGMA application_id={APPLICATION_ID}')
        db.execute('PRAGMA user_version=13')
    with FaceDatabase(config.database) as state:
        db=state.connection
        selected=scans(state,config,2)
        with db:
            for scan in selected:pack_scene(db,scan)
        assert db.execute('SELECT COUNT(*) FROM crop_payloads').fetchone()[0]==1
        values=[r[0] for r in db.execute('SELECT crop FROM observations')]
        assert all(len(v)==69 and get(db,v)==b'pixels'*1000 for v in values)
        with db:
            db.execute('UPDATE observations SET crop=NULL WHERE scan=?',(selected[0],))
            collect(db)
        assert get(db,values[1])==b'pixels'*1000
        with db:
            db.execute('UPDATE observations SET crop=NULL')
            collect(db)
        assert db.execute('SELECT COUNT(*) FROM crop_payloads').fetchone()[0]==0


def test_payload_checksum_and_rollback(tmp_path):
    with FaceDatabase(settings(tmp_path).database) as state:
        db=state.connection
        key=put(db,b'x'*1000)
        db.rollback()
        with pytest.raises(ValueError,match='Missing'):get(db,key)
        with db:
            key=put(db,b'x'*1000)
            db.execute('UPDATE crop_payloads SET data=?',(b'corrupt',))
        with pytest.raises(ValueError,match='checksum'):get(db,key)


def test_decision_context_is_shared_and_round_trips_original_explanation(tmp_path):
    with FaceDatabase(settings(tmp_path).database) as state:
        db=state.connection
        for i in range(3):
            value=dict(observation=str(i),reason='known_identity',policy='test',
                       resource_limits={'max_people_per_lookup':100000},representative_limit=128)
            compact=pack(db,encoded(value))
            assert 'resource_limits' not in json.loads(compact)
            assert unpack(db,compact)==value
        assert db.execute('SELECT COUNT(*) FROM decision_contexts').fetchone()[0]==1


def test_batched_contexts_expand_in_order_and_verify_nested_witnesses(tmp_path):
    import hashlib
    from stash_ai.recognition.decision_contexts import unpack_many
    from tests.test_recognition_identity_report import seed
    config, _, _ = seed(tmp_path, 1)
    with FaceDatabase(config.database) as state:
        db = state.connection
        def share(value):
            raw = json.dumps(value)
            key = hashlib.sha256(raw.encode()).hexdigest()
            db.execute('INSERT INTO decision_contexts VALUES (?,?)', (key, raw))
            return key
        witnesses = share({'support_ids': ['retained']})
        merge = share({'provisional_pool': {'witness_context': witnesses}, 'label': 'merge'})
        policy = share({'merge_context': merge, 'label': 'policy'})
        rows = [json.dumps({'decision_context': policy, 'label': 'inline'}), json.dumps({'decision_context': policy})]
        first, second = unpack_many(db, rows)
        assert [first['label'], second['label']] == ['inline', 'policy']
        assert first['provisional_pool'] == second['provisional_pool'] == {'support_ids': ['retained']}
        first['provisional_pool']['support_ids'].clear()
        assert second['provisional_pool']['support_ids'] == ['retained']
        db.execute("UPDATE decision_contexts SET payload='{}' WHERE id=?", (witnesses,))
        with pytest.raises(ValueError, match='corrupt pooled witnesses'):
            unpack_many(db, rows)
        db.execute('DELETE FROM decision_contexts WHERE id=?', (merge,))
        with pytest.raises(ValueError, match='corrupt candidate decision context'):
            unpack_many(db, rows)

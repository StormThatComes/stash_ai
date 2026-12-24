"""Measure incremental SQLite payload in an isolated synthetic scene, without model weights."""
import argparse
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import tracemalloc

from stash_ai.recognition.paired_vtt import SCHEMA, save, supply


def trial(count):
    if not 1<=count<=10000:
        raise ValueError('Choose between 1 and 10,000 rows per scene.')
    with TemporaryDirectory() as work:
        path=Path(work)/'sample.sqlite'
        db=sqlite3.connect(path)
        try:
            db.executescript('PRAGMA journal_mode=WAL; PRAGMA wal_autocheckpoint=0; PRAGMA user_version=19;'
                             'CREATE TABLE body_observations(id TEXT PRIMARY KEY, scan, contract, embedding);'+SCHEMA)
            # Fixed 4096-element unit vectors. SQLite stores each BLOB separately.
            import numpy as np
            feature=np.zeros(4096,dtype='<f4')
            feature[0]=1
            alternate=feature[::-1].tobytes()
            feature=feature.tobytes()
            rows=[dict(id=str(i),embedding=feature) for i in range(count)]
            db.executemany("INSERT INTO body_observations VALUES (?,'one','cfg',?)",
                           ((r['id'],feature) for r in rows))
            db.commit()
            db.execute('PRAGMA wal_checkpoint(TRUNCATE)').fetchall()
            baseline=path.stat().st_size
            changes=db.total_changes
            with db:
                for r in rows:
                    save(db,r['id'],feature,alternate)
            writes=db.total_changes-changes
            wal=Path(str(path)+'-wal').stat().st_size
            db.execute('PRAGMA wal_checkpoint(TRUNCATE)').fetchall()
            added=path.stat().st_size-baseline
            if tracemalloc.is_tracing():
                raise RuntimeError('Run the memory measurement in its own process.')
            from stash_ai.recognition.body_identity import vector
            vector(dict(embedding=alternate))
            tracemalloc.start()
            try:
                cost=supply(db,'one','cfg',rows,count*(len(alternate)+128))
                peak=tracemalloc.get_traced_memory()[1]
            finally:
                tracemalloc.stop()
            if not all(r.get('_paired_input')==alternate for r in rows):
                raise ValueError('Alternate input round-trip failed.')
            return dict(rows=count,writes=writes,sqlite_growth_bytes=added,wal_before_checkpoint_bytes=wal,
                        accounted_scene_bytes=cost,python_load_peak_bytes=peak,
                        projected_vector_payload_10000_scenes=count*len(alternate)*10000)
        finally:
            db.close()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rows',type=int,default=420)
    print(json.dumps(trial(parser.parse_args().rows),indent=2))

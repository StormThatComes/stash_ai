"""One outcome per completed body cue, independent of stored face detections."""
from collections import Counter
import json

from stash_ai.recognition.database import FaceDatabase
from stash_ai.recognition.body_observations import contract
from stash_ai.recognition.rejection_summary import summary, PREFIX
from tests.test_recognition_body_identity import configuration, scene


def test_cue_outcomes_do_not_count_rows_as_cues(tmp_path):
    cfg = configuration(tmp_path)
    with FaceDatabase(cfg.database) as state:
        db = state.connection
        item, ids = scene(db, cfg, vectors=[[1, 0]]*4, times=[0, 0, 1, 3])
        scan, policy = item['scan'], contract(cfg)
        # One mixed pass/fail, one all-rejected, one empty marker, one
        # uncommitted cue without a marker, and an unrelated policy.
        db.executemany("UPDATE body_observations SET rejected='person_overlap' WHERE id=?",
                       [(ids[0],), (ids[2],)])
        db.execute('DELETE FROM body_cues WHERE scan=? AND cue=3', (scan,))
        db.execute('INSERT INTO body_cues VALUES (?,?,2)', (scan, policy))
        db.execute("INSERT INTO body_cues VALUES (?,'foreign',3)", (scan,))
        db.commit()

        def read():
            outcomes = Counter()
            result = summary(db, scan, cfg, body_cue_counts=outcomes)
            assert result['body'] == {'person_overlap': 2}
            return dict(outcomes)

        expected = dict(body_cues_evaluated=3, body_cues_empty=1,
                        body_cues_all_rejected=1, body_cues_accepted=1)
        assert read() == expected
        statements = []
        db.set_trace_callback(statements.append)
        assert read() == expected
        db.set_trace_callback(None)
        assert not any('FROM body_cues' in sql for sql in statements)
        db.execute('INSERT INTO body_cues VALUES (?,?,3)', (scan, policy))
        assert read() == dict(expected, body_cues_evaluated=4, body_cues_accepted=2)
        db.rollback()
        assert read() == expected

        cached = json.loads(db.execute('SELECT value FROM metadata WHERE key=?', (PREFIX + scan,)).fetchone()[0])
        cached['body']['cues']['body_cues_empty'] = 999
        db.execute('UPDATE metadata SET value=? WHERE key=?', (json.dumps(cached), PREFIX + scan))
        assert read() == expected
        cfg.data['sapiensid']['collection']['enabled'] = False
        counts = Counter()
        summary(db, scan, cfg, body_cue_counts=counts)
        assert not counts

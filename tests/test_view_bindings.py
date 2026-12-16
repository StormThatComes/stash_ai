import json
import sqlite3

from stash_ai.recognition.merged_rivals import view_bindings
from stash_ai.recognition.subcomponent_review import Review


def test_redirected_candidates_keep_before_after_and_cannot_override_live_owner():
    with sqlite3.connect(':memory:') as db:
        db.row_factory = sqlite3.Row
        db.executescript("""
            CREATE TABLE identity_merges(source TEXT, target TEXT);
            CREATE TABLE candidates(id TEXT PRIMARY KEY,person TEXT,status TEXT,payload TEXT);
            CREATE TABLE members(person TEXT);
            INSERT INTO identity_merges VALUES ('temporary-B','A');
            INSERT INTO candidates VALUES ('id','A','accepted','{}');
            INSERT INTO members VALUES ('A');
        """)
        mapping = {'A':'A','temporary-B':'B'}
        review = Review(db,mapping)
        plan = dict(people=('A','temporary-B'),component_context='merged')
        review.note(plan,'protected_history',simulated=True)
        review.save()
        assert not view_bindings(db,{'A'},{'B'})
        review.note(plan,'applied')
        review.save()
        records = json.loads(db.execute('SELECT payload FROM candidates').fetchone()[0])['final_view_review']
        assert {r['mapped'] for r in records if r['reason']=='applied'}=={'A','B'}
        assert view_bindings(db,{'A'},{'B'})=={'B':'A'}
        db.execute("INSERT INTO members VALUES ('B')")
        assert not view_bindings(db,{'A'},{'B'})

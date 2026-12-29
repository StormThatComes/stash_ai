"""Ranking eviction must stay exact without walking the entire metadata table per save."""
from contextlib import closing
import sqlite3

import pytest

from stash_ai.recognition.vtt_ranking_cache import Ranking


PREFIX = 'vtt-ranking-cache:'


def ranking(db):
    db.execute('CREATE TABLE metadata(key TEXT PRIMARY KEY, value TEXT NOT NULL)')
    obj = Ranking.__new__(Ranking)
    obj.db, obj.enabled, obj.hit, obj.limit = db, True, False, 12000
    obj.inputs = lambda **kwargs: 'a' * 64
    return obj


def write(obj, key):
    obj.key = PREFIX + str(key)
    obj.save([])


def retained(db):
    return [(k, v) for k, v in db.execute('SELECT key,value FROM metadata ORDER BY rowid')
            if k.startswith(PREFIX)]


def test_vm_cost_of_appending_does_not_scale_with_existing_ranks():
    with closing(sqlite3.connect(':memory:')) as db:
        obj = ranking(db)
        obj.limit = 20000000
        db.executemany('INSERT INTO metadata VALUES (?,?)',
                       ((PREFIX + str(i), 'data') for i in range(10000)))
        write(obj, 'prime')
        ticks = []
        db.set_progress_handler(lambda: ticks.append(1), 100)
        for i in range(10):
            db.execute("INSERT OR REPLACE INTO metadata VALUES ('progress', ?)", (str(i),))
            write(obj, 'append-' + str(i))
        db.set_progress_handler(None, 0)
        assert len(ticks) < 500
        assert len(retained(db)) == 10011


@pytest.mark.parametrize('other', [False, True])
def test_eviction_after_replacement_edit_and_limit_change(tmp_path, other):
    path = tmp_path / 'ranks.sqlite'
    with closing(sqlite3.connect(path)) as db, closing(sqlite3.connect(path)) as peer:
        obj = ranking(db)
        db.execute("INSERT INTO metadata VALUES ('untouched','base')")
        for i in range(7):
            write(obj, i)
        for cycle in range(3):
            writer = peer if other else db
            with writer:
                writer.execute('DELETE FROM metadata WHERE key=?', (PREFIX + '0',))
                writer.execute('UPDATE metadata SET value=? WHERE key=?', ('ü' * 432, PREFIX + '1'))
                writer.execute('INSERT OR REPLACE INTO metadata VALUES (?,?)', (PREFIX + '2', 'ą' * 1400))
            before = retained(db)
            obj.limit = [4700, 1700, 650][cycle]
            write(obj, 5)
            actual = retained(db)
            assert actual[-1][0] == PREFIX + '5'
            expected = [(k, v) for k, v in before if k != PREFIX + '5'] + [actual[-1]]
            while sum(len(k) + len(v.encode()) + 256 for k, v in expected) > obj.limit:
                expected.pop(0)
            assert actual == expected
            assert db.execute("SELECT value FROM metadata WHERE key='untouched'").fetchone() == ('base',)


def test_failed_ranking_write_rolls_back_old_entry_and_budget():
    with closing(sqlite3.connect(':memory:')) as db:
        obj = ranking(db)
        for i in range(5):
            write(obj, i)
        initial = retained(db)
        db.execute("CREATE TRIGGER injection BEFORE DELETE ON metadata "
                   "BEGIN SELECT RAISE(ABORT,'disk error'); END")
        obj.limit = 620
        with pytest.raises(sqlite3.IntegrityError, match='disk error'):
            write(obj, 'new')
        assert retained(db) == initial
        db.execute('DROP TRIGGER injection')
        write(obj, 'new')
        assert [k for k, _ in retained(db)] == [PREFIX + 'new']

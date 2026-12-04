import sqlite3
from contextlib import closing

from benchmarks.benchmark_recognition_replay import fixture
from benchmarks.benchmark_recorded_rebuild import run
from stash_ai.recognition.config import load
from stash_ai.recognition.database import FaceDatabase


def test_recorded_scaling_runs_independent_rebuilds_on_copies(tmp_path):
    path = tmp_path / 'settings.yml'
    path.write_text('version: 1\n')
    config = load(path)
    with FaceDatabase(config.database) as state:
        fixture(state, 6)
    with closing(sqlite3.connect(config.database)) as db:
        before = list(db.iterdump())
    rows = list(run(config, [3, 6]))
    assert [r['effective_scenes'] for r in rows] == [3, 6]
    assert all(r['counters']['sample_comparisons'] > 0 for r in rows)
    with closing(sqlite3.connect(config.database)) as db:
        assert list(db.iterdump()) == before

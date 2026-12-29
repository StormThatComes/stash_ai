"""Capacity forecasts must account for unmodelled cues and actual stored projections."""
from contextlib import closing
from types import SimpleNamespace
import sqlite3

import pytest

from stash_ai.recognition.capacity import estimate
from stash_ai.recognition.cli import parser
from stash_ai.recognition.config import defaults
from stash_ai.recognition.models import namespace


def test_remainder_explicit_unknown_and_two_rates(tmp_path):
    cfg = SimpleNamespace(data=defaults())
    with closing(sqlite3.connect(':memory:')) as db:
        db.executescript('''CREATE TABLE metadata(key TEXT,value TEXT);
          CREATE TABLE scans(id TEXT,scope TEXT,namespace TEXT,scene TEXT,status TEXT);
          CREATE INDEX lookup ON scans(scope,namespace,scene);
          CREATE TABLE observations(id TEXT,scan TEXT,cue INTEGER,embedding BLOB,crop BLOB,geometry TEXT,quality TEXT);
          CREATE TABLE body_observations(id TEXT,scan TEXT,cue INTEGER,embedding BLOB,crop BLOB,geometry TEXT,quality TEXT);
          CREATE TABLE person_evidence(observation TEXT,metadata TEXT,embedding BLOB,crop BLOB);''')
        db.executemany("INSERT INTO scans VALUES (?,'scope',?,?,'complete')",
                       [(str(i),namespace(cfg),str(i)) for i in range(1,11)])
        db.execute("INSERT INTO observations VALUES ('f','10',0,zeroblob(2048),NULL,'[]','{}')")
        db.execute("INSERT INTO body_observations VALUES ('b','10',0,zeroblob(16384),NULL,'[]','{}')")
        db.execute("INSERT INTO person_evidence VALUES ('f','{}',zeroblob(40),NULL)")
        db.execute("INSERT INTO person_evidence VALUES ('f','{}',zeroblob(16384),zeroblob(5))")
        db.execute("INSERT INTO person_evidence VALUES ('foreign','{}',zeroblob(16384),NULL)")
        db.execute('pragma query_only=ON')
        subtotal = estimate(db, cfg, sample_scenes=2, overhead=1)
        assert subtotal['sampled_scenes'] == ['1','10']
        assert subtotal['unmodelled_frames'] == 900000
        assert subtotal['projected_all_frames_bytes'] is None
        assert subtotal['components']['faces']['target_rows'] == 4200000
        result = estimate(db, cfg, sample_scenes=2, overhead=1, other_faces=.5, other_bodies=1)
        assert result['unmodelled_frames'] == 0
        assert result['components']['faces']['target_rows'] == 4650000
        assert result['components']['bodies']['target_rows'] == 5100000
        assert result['projected_all_frames_bytes'] == (2048+4+40+4+16384+5)*4650000+(16384+4)*5100000
        zero = estimate(db, cfg, positive_fraction=0, other_faces=0, other_bodies=0)
        assert zero['projected_all_frames_bytes'] == 0


def test_other_cue_rates_require_both_finite_nonnegative_values():
    args = ['estimate-capacity', '--other-faces-per-cue', '.5']
    with pytest.raises(SystemExit):
        parser().parse_args(args)
    for invalid in ['nan', 'inf', '-2']:
        with pytest.raises(SystemExit):
            parser().parse_args([*args, '--other-bodies-per-cue', invalid])
    assert parser().parse_args([*args, '--other-bodies-per-cue','1']).other_faces_per_cue == .5

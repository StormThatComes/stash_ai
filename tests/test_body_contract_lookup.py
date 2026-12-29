"""Global matching pays for old collection policies only if retained rows need them."""
import sqlite3

import pytest

from stash_ai.recognition import body_global, body_global_banks, body_observations
from tests.test_recognition_body_scaling import fixture


def test_new_catalogue_does_not_enumerate_obsolete_revisions(tmp_path, monkeypatch):
    cfg, state = fixture(tmp_path, [[1., 0.], [0., 1.]])
    try:
        db = state.connection
        def unexpected(*args, **kwargs):
            pytest.fail('A current-only database should not reconstruct historical policies')
        monkeypatch.setattr(body_observations, '_contact_contracts', unexpected)
        assert len(body_global_banks.banks(db, cfg, 'scope', 'ns')) == 2
        report = body_global.report(db, cfg, 'scope', 'ns')
        assert report['search']['identity_pairs'] == 1
        assert 'incompatible_body_reference_scenes' not in report
    finally:
        state.__exit__(None, None, None)


@pytest.mark.parametrize('unknown', ['!', '~'])
def test_retained_contract_on_either_side_remains_an_unknown_rival(tmp_path, monkeypatch, unknown):
    cfg, state = fixture(tmp_path, [[1., 0.], [0., 1.]])
    try:
        db = state.connection
        original = body_observations._contact_contracts
        calls = []
        def counted(config):
            calls.append(config)
            return original(config)
        monkeypatch.setattr(body_observations, '_contact_contracts', counted)
        expected = body_observations.contract(cfg)
        # One altered scan must invalidate the current-only fast path immediately.
        db.execute("UPDATE body_observations SET contract=? WHERE scan IN "
                   "(SELECT id FROM scans WHERE scene='2')", (unknown,))
        report = body_global.report(db, cfg, 'scope', 'ns')
        assert report['incompatible_body_reference_scenes'] == ['2']
        assert len(calls) == 1
        db.execute('UPDATE body_observations SET contract=?', (expected,))
        report = body_global.report(db, cfg, 'scope', 'ns')
        assert 'incompatible_body_reference_scenes' not in report
        assert len(calls) == 1
    finally:
        state.__exit__(None, None, None)


def test_matching_history_is_retained_and_ordered(tmp_path):
    cfg, state = fixture(tmp_path, [[1., 0.], [0., 1.]])
    try:
        db = state.connection
        all_versions = body_observations.compatible_contracts(cfg)
        db.execute("UPDATE body_observations SET contract=? WHERE scan IN "
                   "(SELECT id FROM scans WHERE scene='2')", (all_versions[1],))
        assert body_observations.compatible_contracts(cfg, db=db) == all_versions
        assert len(body_global_banks.banks(db, cfg, 'scope', 'ns')) == 2
        report = body_global.report(db, cfg, 'scope', 'ns')
        assert 'incompatible_body_reference_scenes' not in report
    finally:
        state.__exit__(None, None, None)


def test_current_scan_probe_skips_rows_in_the_middle(tmp_path):
    from tests.test_recognition_body_identity import configuration
    config = configuration(tmp_path)
    expected = body_observations.contract(config)
    db = sqlite3.connect(':memory:')
    try:
        db.executescript('CREATE TABLE scans(id TEXT PRIMARY KEY);'
                         'CREATE TABLE observations(id TEXT PRIMARY KEY);' + body_observations.SCHEMA)
        db.execute("INSERT INTO scans VALUES ('one')")
        def add(offset, stop):
            db.executemany("INSERT INTO body_observations VALUES (?, 'one', ?, ?, ?, NULL, '{}', '{}', NULL, NULL, NULL)",
                           ((str(i), i, i, expected) for i in range(offset, stop)))
        def measure():
            calls = []
            db.set_progress_handler(lambda: calls.append(1), 1)
            try:
                assert body_observations.compatible_contracts(config, db=db) == [expected]
            finally:
                db.set_progress_handler(None, 0)
            return len(calls)
        add(0, 10)
        before = measure()
        add(10, 2000)
        assert measure() < 2 * before
    finally:
        db.close()

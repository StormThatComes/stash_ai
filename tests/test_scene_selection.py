"""Explicit tagging selections retain one Stash identity from CLI to DB resume."""
from collections import Counter
import json
from types import SimpleNamespace

import pytest

from stash_ai.commands.arguments import parse_args
from stash_ai.db.validation.initialization import check_initializations
from stash_ai.runtime.context import RuntimeContext
from stash_ai.storage.store import StateStore


def selected(app, *ids):
    flags = [value for scene in ids for value in ('--scene-id', scene)]
    return parse_args(app, ['--db-init', '--models', 'wd', *flags])


def settings():
    return [SimpleNamespace(source=SimpleNamespace(key='wd'))]


@pytest.mark.parametrize('invalid', ['', '00', '0', '-1', '١', '1.0', 'ABC'])
def test_invalid_scene_selection_is_rejected_before_authorization(invalid):
    with pytest.raises(SystemExit) as caught:
        selected(RuntimeContext(), invalid)
    assert caught.value.code == 2


def test_padded_scene_selection_is_unique_and_keeps_user_order():
    assert selected(RuntimeContext(), '002', '1', '2', '01').scene_id == ['2', '1']


def test_db_init_stores_the_same_id_returned_by_stash_and_can_resume(tmp_path):
    app = RuntimeContext()
    path = tmp_path / 'state.db'
    with StateStore(path, 'scope') as store:
        init = store.initialization
        init.configure(app, selected(app, '001'), settings())
        init.enroll({'id': '1'})
        init.finish_scan(['1'], errors=0)
        raw, = store.connection.execute('SELECT selection FROM db_initializations').fetchone()
        assert json.loads(raw) == ['1']
    with StateStore(path, 'scope') as store:
        init = store.initialization
        init.configure(app, selected(app, '1'), settings())
        assert init.pending('1')
        with pytest.raises(RuntimeError, match='original'):
            init.configure(app, selected(app, '2'), settings())


def test_prior_padded_selection_keeps_pending_and_confirmed_removed_rows(tmp_path):
    path = tmp_path / 'state.db'
    with StateStore(path, 'scope') as store:
        db = store.connection
        with db:
            db.execute('INSERT INTO db_initializations VALUES (?,?,?,0)', ('scope', '["wd"]', '["001","0002"]'))
            db.execute('INSERT INTO db_init_scenes VALUES (?,?,?,0)', ('scope', '1', '["7"]'))
            db.execute('INSERT INTO db_init_scenes VALUES (?,?,?,1)', ('scope', '0002', '[]'))
            db.execute('INSERT INTO input_checks VALUES (?,?,?,?)', ('scope', '0002', 'wd', 'deleted'))
        errors = Counter()
        check_initializations(db, errors)
        assert not errors
    app = RuntimeContext()
    with StateStore(path, 'scope') as store:
        init = store.initialization
        init.configure(app, selected(app, '1', '2'), settings())
        assert init.pending('1') and init.owned['1'] == {'7'}
        assert '2' in init.removed
        init.enroll({'id': '2'})
        init.retire('2')
        assert not init.pending('2')
        init.finish_scan(['1'], errors=0)
        assert init.run.scanned
        assert store.connection.execute('SELECT COUNT(*) FROM db_init_scenes').fetchone()[0] == 2


@pytest.mark.parametrize('operation', ['enroll', 'retire'])
def test_wrong_scene_cannot_be_recorded_in_explicit_db_init(tmp_path, operation):
    app = RuntimeContext()
    with StateStore(tmp_path / 'state.db', 'scope') as store:
        init = store.initialization
        init.configure(app, selected(app, '1'), settings())
        with pytest.raises(ValueError):
            if operation == 'enroll':
                init.enroll({'id': '2'})
            else:
                init.retire('2')
        assert not store.connection.execute('SELECT 1 FROM db_init_scenes').fetchall()
        assert not store.connection.execute('SELECT 1 FROM input_checks').fetchall()


def test_padded_pending_storage_key_does_not_authorize_another_scene_row(tmp_path):
    path = tmp_path / 'state.db'
    with StateStore(path, 'scope') as store:
        db = store.connection
        with db:
            db.execute('INSERT INTO db_initializations VALUES (?,?,?,0)', ('scope', '["wd"]', '["1"]'))
            db.execute('INSERT INTO db_init_scenes VALUES (?,?,?,0)', ('scope', '01', '["7"]'))
        errors = Counter()
        check_initializations(db, errors)
        assert errors['db_init_invalid'] == 1
    with pytest.raises(ValueError, match='Invalid DB initialization scene'):
        with StateStore(path, 'scope'):
            pass

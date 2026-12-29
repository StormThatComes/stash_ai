"""Scene-local marker edits must survive all publication entry points."""
from copy import deepcopy
import json
import sqlite3

import pytest

from stash_ai.commands import bootstrap
from stash_ai.commands.arguments import parse_args
from stash_ai.evidence.labels import AI
from stash_ai.publication.overrides import scene_rules
from stash_ai.runtime.context import RuntimeContext
from tests.helpers.cleanup import FastStash, install
from tests.helpers.runtime import runtime as app


def config(tmp_path):
    path = tmp_path / 'tagger.yml'
    path.write_text('version: 1\nscene_overrides:\n  "1":\n    protect_marker_ids: ["7"]\n')
    return path


def test_cleanup_respects_override_from_snapshot_after_file_removed(tmp_path):
    runtime = RuntimeContext()
    path = config(tmp_path)
    args = parse_args(runtime, ['--cleanup-only', '--model-config', str(path)])
    path.unlink()
    with args.configuration_snapshot.use():
        bootstrap.policies(runtime, args, hierarchy_only=False, cleanup_only=True)
    assert runtime.SCENE_OVERRIDES['1']['protect_marker_ids'] == ['7']


def test_zero_padded_marker_id_matches_stash_id_once():
    assert scene_rules({'1': {'protect_marker_ids': ['007', 7]}})['1']['protect_marker_ids'] == ['7']


@pytest.mark.usefixtures('reset_progress')
@pytest.mark.parametrize('dry', [True, False])
def test_backfill_uses_protection_before_resolving_groups(tmp_path, monkeypatch, capsys, dry):
    monkeypatch.setattr(app, 'SCENE_OVERRIDES', {})
    stash = FastStash(dry)
    protected = deepcopy(stash.marker(AI, 'manual_edit', '7'))
    stash.marker(AI, 'second', '8')
    install(monkeypatch, stash)
    path = config(tmp_path)
    args = ['--sync-marker-groups-only', '--state-db', str(tmp_path / 'state.sqlite3'),
            '--model-config', str(path), '--verbose']
    if dry:
        args.append('--dry-run')
    assert app.main(args) == 0
    log = capsys.readouterr().out
    assert stash.scene['scene_markers'][0] == protected
    assert 'm:manual_edit' not in stash.tags and 'm:manual_edit' not in log
    assert 'markers_protected=1' in log and 'markers_updated=1' in log
    if dry:
        assert not stash.writes
    else:
        assert [payload['id'] for op, payload in stash.writes if op == 'update'] == ['8']
        stash.writes.clear()
        assert app.main(args) == 0
        assert not stash.writes
        path.write_text('version: 1\n')
        assert app.main(args) == 0
        assert [payload['id'] for op, payload in stash.writes if op == 'update'] == ['7']


@pytest.mark.usefixtures('reset_progress')
def test_backfill_records_success_before_lost_ack_and_retries_only_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(app, 'SCENE_OVERRIDES', {})
    stash = FastStash()
    for marker in ('1', '2'):
        stash.marker(AI, 'example', marker)
    install(monkeypatch, stash)
    update = stash.update_marker

    def fail_second(payload):
        if payload['id'] == '2':
            raise RuntimeError('No acknowledgement')
        update(payload)

    monkeypatch.setattr(stash, 'update_marker', fail_second)
    args = ['--sync-marker-groups-only', '--state-db', str(tmp_path / 'state.sqlite3')]
    assert app.main(args) == 1
    with sqlite3.connect(tmp_path / 'state.sqlite3.runs.sqlite3') as db:
        counts = json.loads(db.execute('SELECT counts FROM runs').fetchone()[0])
    db.close()
    assert counts['markers_updated'] == 1
    assert counts['mutation_marker_update_confirmed'] == 1
    assert counts['mutation_unknown'] == 1
    monkeypatch.setattr(stash, 'update_marker', update)
    assert app.main(args) == 0
    assert [payload['id'] for op, payload in stash.writes if op == 'update'] == ['1', '2']


@pytest.mark.parametrize('scene,marker', [('0', 1), ('1', 0), ('1', '00')])
def test_zero_ids_cannot_be_protected(scene, marker):
    with pytest.raises(ValueError, match='positive'):
        scene_rules({scene: {'protect_marker_ids': [marker]}})


@pytest.mark.usefixtures('reset_progress')
def test_explicit_missing_override_file_fails_before_stash(tmp_path, monkeypatch):
    monkeypatch.setattr(app.services, 'create_stash_client', lambda *_: pytest.fail('unexpected client'))
    with pytest.raises(FileNotFoundError):
        app.main(['--sync-marker-groups-only', '--model-config', str(tmp_path / 'missing.yml'),
                  '--state-db', str(tmp_path / 'state.sqlite3')])

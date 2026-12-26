"""Overlapping runs may change scene selections without a checkpoint error."""
import sqlite3

import pytest

from stash_ai.recognition import rebuild, replay_checkpoint
from stash_ai.recognition.database import FaceDatabase
from tests.test_recognition_clustering import setup
from tests.test_recognition_replay_checkpoints import (
    configured, count_replay, files, interrupt, selection,
)


class Messages:
    def __init__(self):
        self.failures = []

    def optional(self, name, callback):
        try:
            return callback()
        except Exception as error:
            self.failures.append((name, type(error)))


@pytest.mark.parametrize('mode', ['snapshot', 'incremental'])
@pytest.mark.parametrize('second', [slice(2, 4), slice(0, 1)])
def test_different_selection_is_a_cold_miss(tmp_path, monkeypatch, mode, second):
    config = configured(setup(tmp_path), rebuild_checkpoint_mode=mode)
    with FaceDatabase(config.database) as state:
        rows = selection(state, config, count=4)
        rebuild.rebuild_selected(state, rows[:2], config)
        report = Messages()
        monkeypatch.setattr(replay_checkpoint, 'current_report', lambda: report)
        calls = count_replay(monkeypatch)
        selected = rows[second]
        rebuild.rebuild_selected(state, selected, config)
        assert calls == [row['scan'] for row in selected]
        assert report.failures == []
        counts = state.last_rebuild_profile['counts']
        assert counts['checkpoint_selection_misses'] == 3  # strict, selected, ready
        assert not counts.get('checkpoint_rejections')
        assert not counts.get('checkpoint_resumed_scenes')


@pytest.mark.parametrize('field', ['cursor', 'selected'])
def test_bad_header_remains_an_optional_failure(tmp_path, monkeypatch, field):
    config = configured(setup(tmp_path), rebuild_checkpoint_mode='snapshot')
    with FaceDatabase(config.database) as state:
        rows = selection(state, config, count=4)
        interrupt(monkeypatch, state, rows[:3], config)
        _, _, generation = files(config)
        db = sqlite3.connect(generation)
        try:
            with db:
                db.execute("UPDATE metadata SET value=json_set(value,?,0) WHERE key='state'",
                           ('$.cursor' if field == 'cursor' else '$.selected[0].scan',))
        finally:
            db.close()
        report = Messages()
        monkeypatch.setattr(replay_checkpoint, 'current_report', lambda: report)
        calls = count_replay(monkeypatch)
        rebuild.rebuild_selected(state, rows[2:], config)
        assert calls == [row['scan'] for row in rows[2:]]
        assert report.failures == [('rebuild_checkpoint_reuse', ValueError)]
        assert state.last_rebuild_profile['counts']['checkpoint_rejected_dependencies'] == 1

"""Reusing local face groups must still support committed replay checkpoints."""
import json

import pytest

from stash_ai.recognition.database import FaceDatabase
from tests.test_recognition_rebuild import changed, library, partition, run, two_people


@pytest.mark.parametrize('mode', ['snapshot', 'incremental'])
@pytest.mark.parametrize('interval', [1, 10])
def test_cached_scene_at_periodic_or_final_checkpoint(tmp_path, monkeypatch, mode, interval):
    config, _, services, _ = library(tmp_path / 'warm', monkeypatch, two_people())
    config = changed(config, clustering={'anchor_view_matching': True}, execution={
        'profile_rebuild': True, 'rebuild_workers': 1,
        'rebuild_checkpoint_scenes': interval, 'rebuild_checkpoint_mode': mode,
    })
    for selected in [('1',), ('2',), ('1', '2')]:
        assert run(config, services, *selected) == 0
    with FaceDatabase(config.database) as state:
        summary = state.connection.execute('SELECT summary FROM runs ORDER BY rowid DESC LIMIT 1').fetchone()[0]
        counts = json.loads(summary)['rebuild_profile']['counts']
        assert counts['strict-scene_cache_hits'] == 2
        assert not counts.get('checkpoint_failures')
        # Strict replay saves both completed prefixes at interval=1, otherwise
        # only the final prefix. Both late phases save the full two scenes.
        assert counts['checkpoint_saved_scenes'] == (7 if interval == 1 else 6)
    cold, _, services, _ = library(tmp_path / 'cold', monkeypatch, two_people())
    cold = changed(cold, clustering={'anchor_view_matching': True},
                   execution={'rebuild_checkpoint_scenes': 0, 'derived_cache_bytes': 0})
    assert run(cold, services, '1', '2') == 0
    assert partition(config) == partition(cold)

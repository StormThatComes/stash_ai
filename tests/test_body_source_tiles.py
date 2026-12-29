"""One physical VTT exposure cannot establish an independent body identity."""
from contextlib import nullcontext

import pytest

from stash_ai.recognition import paged_references
from stash_ai.recognition.body_identity import independent, rebuild
from stash_ai.recognition.database import FaceDatabase, encoded
from stash_ai.recognition.scene_artifacts import body_key
from tests.test_recognition_body_identity import configuration, scene
from tests.test_recognition_global_body_pixels import addresses, evidence


def place(db, item, offsets):
    """Supply distinct clocks and crop digests, including alternate sheet URLs."""
    sheet = item['scene'] + '.jpg'
    manifest = dict(sheets=[[sheet, 'a' * 64]], cues=[
        [float(i), float(i) + .5, sheet, [x, 0, 480, 270]] for i, x in enumerate(offsets)])
    db.execute('UPDATE scans SET manifest=? WHERE id=?', (encoded(manifest), item['scan']))


@pytest.mark.parametrize('tiles, accepted', [
    ([0, 0, 0], False), ([0, 480, 0], False), ([0, 480, 960], True),
])
def test_body_same_tile_different_crops(tmp_path, tiles, accepted):
    config = configuration(tmp_path)
    with FaceDatabase(config.database) as state:
        db = state.connection
        item, _ = scene(db, config)
        place(db, item, tiles)
        db.commit()
        rebuild(state, [item], config, {item['scan']: []})
        statuses = [r[0] for r in db.execute('SELECT status FROM body_members')]
        assert len(statuses) == 3
        assert all((status == 'accepted') == accepted for status in statuses)


@pytest.mark.parametrize('second, accepted', [(0, False), (480, True)])
def test_reimported_body_tile_does_not_confirm_a_singleton(tmp_path, second, accepted):
    config = configuration(tmp_path)
    config.data['sapiensid']['global_matching'].update(enabled=True, min_support=2)
    config.data['sapiensid']['identities'].update(min_support=2, attach_min_support=1)
    with FaceDatabase(config.database) as state:
        db = state.connection
        first, _ = scene(db, config, '1', vectors=[[1, 0]])
        other, _ = scene(db, config, '2', vectors=[[1, 0]])
        place(db, first, [0])
        place(db, other, [second])
        db.commit()
        rebuild(state, [first, other], config, {first['scan']: [], other['scan']: []})
        statuses = [r[0] for r in db.execute('SELECT status FROM body_members')]
        assert len(statuses) == 2
        assert all((status == 'accepted') == accepted for status in statuses)


def test_manifest_alone_invalidates_local_plan(tmp_path):
    config = configuration(tmp_path)
    with FaceDatabase(config.database) as state:
        db = state.connection
        item, _ = scene(db, config)
        place(db, item, [0, 480, 960])
        before = body_key(db, item['scan'], config)
        place(db, item, [0, 480, 0])
        assert body_key(db, item['scan'], config) != before


def test_support_keeps_alternate_crop_edges():
    rows = [dict(id=str(i), scan='s', cue=i, _source_tile=tile,
                 quality=encoded(dict(quality=dict(pixel_digest=pixel))))
            for i, (tile, pixel) in enumerate([('a', 'x'), ('a', 'y'), ('b', 'x')])]
    selected = independent(rows, dict(min_appearance_distance=0))
    assert {row['id'] for row in selected} == {'1', '2'}


@pytest.mark.parametrize('paged', [False, True])
def test_recropped_tile_has_veto_power_but_does_not_weight_mean(tmp_path, paged):
    config = configuration(tmp_path)
    config.data['execution']['rebuild_storage'] = 'disk'
    with FaceDatabase(config.database) as state:
        db = state.connection
        _, left_ids = scene(db, config, '1', vectors=[[1, 0], [-1, 0], [0, 1]])
        _, right_ids = scene(db, config, '2', vectors=[[1, 0]])
        left = addresses(left_ids, ['a', 'b', 'c'])
        left[0]['_source_tile'] = left[1]['_source_tile'] = 'repeated'
        right = addresses(right_ids, ['d'])
        with paged_references.scope(config) if paged else nullcontext():
            if paged:
                left, right = paged_references.rows(left), paged_references.rows(right)
            assert evidence(db, config).compare(left, right) == (.5, -1.)

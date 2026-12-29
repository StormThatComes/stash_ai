import json
import sqlite3

import pytest

from stash_ai.recognition.clustering import cluster_scene, matching_policy
from stash_ai.recognition.database import FaceDatabase
from stash_ai.recognition.rebuild import _copy_selection, rebuild_selected, sample_key
from stash_ai.recognition.sharpness_gates import failure
from tests.test_recognition_clustering import setup, scan


DIRECTIONAL_FIELDS = {'directional_sharpness', 'directional_sharpness_angle', 'directional_sharpness_tiles'}
REGIONAL_FIELDS = {'regional_sharpness', 'regional_sharpness_regions'}
TEXTURE_FIELDS = {'texture_sharpness', 'texture_sharpness_regions'}
DETAIL_FIELDS = DIRECTIONAL_FIELDS | REGIONAL_FIELDS | TEXTURE_FIELDS | {'detail_sharpness'}
BASE_FIELDS = {'pose_deviation', 'pixels', 'sharpness', 'roll_deviation', 'alignment_valid', 'alignment_error',
               'alignment_scale', 'alignment_coverage', 'alignment_face_coverage', 'view_shot',
               'transition_verified', 'face_profile', 'complete', 'landmarks_inside', 'landmark_box_valid'}


@pytest.mark.parametrize('sharpness,split,reason', [
    (80., {}, None),
    (80., dict(focus_sharpness=None, motion_sharpness=None, sharpness_confidence=0.), None),
    (80., dict(focus_sharpness=10., motion_sharpness=80., sharpness_confidence=.9), 'focus_sharpness'),
    (80., dict(focus_sharpness=80., motion_sharpness=10., sharpness_confidence=.9), 'motion_sharpness'),
    (1., dict(focus_sharpness=80., motion_sharpness=80., sharpness_confidence=.9), None),
    (1., dict(focus_sharpness=80., motion_sharpness=80., sharpness_confidence=.59), 'sharpness'),
], ids=['legacy', 'unavailable', 'focus-rejected', 'motion-rejected', 'split-passed', 'low-confidence'])
def test_scratch_drops_unused_quality_and_pixels_without_changing_sample_identity(tmp_path, sharpness, split, reason):
    config = setup(tmp_path)
    settings = dict(sharpness_mode='split', min_sharpness=70., min_focus_sharpness=40., min_motion_sharpness=50.)
    with FaceDatabase(config.database) as database:
        identifier, _ = scan(database, config, '1')
        for row in database.connection.execute('SELECT id,quality FROM observations').fetchall():
            quality = json.loads(row['quality'])
            for key in ('focus_sharpness', 'motion_sharpness', 'sharpness_confidence'):
                quality.pop(key, None)
            quality.update(sharpness=sharpness, **split)
            if not split:
                # Recreate an observation recorded before the detail estimators.
                quality.pop('kim_blur', None)
                for key in DETAIL_FIELDS | {'regional_detail', 'face_texture', 'detail_sharpness_tiles', 'detail_sharpness_method'}:
                    quality.pop(key, None)
            database.connection.execute('UPDATE observations SET quality=? WHERE id=?',
                                        (json.dumps(quality), row['id']))
        database.connection.commit()
        selected = [{'scene': '1', 'scan': identifier}]
        original = database.connection.execute('SELECT o.*,s.scope,s.namespace,s.scene,s.input_sha '
            'FROM observations o JOIN scans s ON s.id=o.scan ORDER BY o.id').fetchall()
        with sqlite3.connect(':memory:') as replay:
            replay.row_factory = sqlite3.Row
            _copy_selection(database, replay, selected, 'scope', 'ns')
            for row in replay.execute('SELECT * FROM observations ORDER BY id'):
                source = next(item for item in original if item['id'] == row['id'])
                compact = json.loads(row['quality'])
                original_quality = json.loads(source['quality'])
                detail_fields = DETAIL_FIELDS if split else set()
                kim_fields = {'_kim_measured'} if split else set()
                retained_split = {key: value for key, value in split.items() if value is not None}
                assert set(compact) == BASE_FIELDS | set(retained_split) | detail_fields | kim_fields
                for key in detail_fields | {'complete', 'landmarks_inside', 'landmark_box_valid'}:
                    assert compact[key] == original_quality[key]
                if split:
                    score = original_quality['directional_sharpness']
                    for floor, expected in ((score, None), (score + .01, 'directional_sharpness')):
                        gate = dict(sharpness_mode='detail', min_directional_sharpness=floor)
                        assert failure(original_quality, gate) == failure(compact, gate) == expected
                else:
                    gate = dict(sharpness_mode='detail', min_directional_sharpness=100.)
                    assert failure(original_quality, gate) == failure(compact, gate) == 'detail_evidence_missing'
                texture_floor = original_quality['texture_sharpness'] if split else 1.
                assert texture_floor > 0
                texture_gate = dict(sharpness_mode='detail', min_texture_sharpness=texture_floor)
                expected_texture = None if split else 'detail_evidence_missing'
                assert failure(original_quality, texture_gate) == failure(compact, texture_gate) == expected_texture
                for threshold in (0., 100.):
                    detail_gate = dict(sharpness_mode='detail', min_sharpness=threshold)
                    assert failure(original_quality, detail_gate) is failure(compact, detail_gate) is None
                assert all(compact[key] == value for key, value in retained_split.items())
                assert failure(json.loads(source['quality']), settings) == failure(compact, settings) == reason
                assert json.loads(row['quality'])['view_shot'] == json.loads(source['quality'])['view_shot']
                assert json.loads(row['quality'])['transition_verified'] == json.loads(source['quality'])['transition_verified']
                assert json.loads(row['quality'])['face_profile'] == json.loads(source['quality'])['face_profile']
                assert row['crop'] is None
                assert row['source'] == '' and row['rect'] == '[]'
                assert row['geometry'] == source['geometry'] and row['embedding'] == source['embedding']
                assert replay.execute('SELECT sample_key FROM sample_keys WHERE observation=?',
                                      (row['id'],)).fetchone()[0] == sample_key(source)
        rebuild_selected(database, selected, config)
        current = database.connection.execute('SELECT * FROM observations ORDER BY id').fetchall()
        assert [row['quality'] for row in current] == [row['quality'] for row in original]
        payloads = [json.loads(row[0]) for row in database.connection.execute('SELECT payload FROM candidates')]
        assert payloads and all(payload['reference_context'] for payload in payloads)


def test_pose_aware_replay_retains_only_pose_not_full_quality(tmp_path):
    config = setup(tmp_path, {'max_anchor_pose_deviation': 0.2})
    with FaceDatabase(config.database) as database:
        identifier, _ = scan(database, config, '1')
        selected = [{'scene': '1', 'scan': identifier}]
        with sqlite3.connect(':memory:') as replay:
            replay.row_factory = sqlite3.Row
            _copy_selection(database, replay, selected, 'scope', 'ns', retain_pose=True)
            rows = replay.execute('SELECT quality,crop FROM observations').fetchall()
            assert rows
            assert all(json.loads(row['quality'])['pose_deviation'] == 0.0
                       and set(json.loads(row['quality'])) == BASE_FIELDS | DETAIL_FIELDS | {'sharpness_confidence', '_kim_measured'}
                       and row['crop'] is None for row in rows)


def test_normal_incremental_matching_still_records_reusable_context(tmp_path):
    config = setup(tmp_path)
    with FaceDatabase(config.database) as database:
        identifier, _ = scan(database, config, '1')
        result = cluster_scene(database, identifier, config)
        before = [tuple(row) for row in database.connection.execute('SELECT * FROM candidates')]
        assert cluster_scene(database, identifier, config) == result
        assert before == [tuple(row) for row in database.connection.execute('SELECT * FROM candidates')]
        assert database.connection.execute('SELECT COUNT(*) FROM candidates WHERE policy=? '
            "AND json_extract(payload,'$.reference_context') IS NOT NULL", (matching_policy(config),)).fetchone()[0] == 3

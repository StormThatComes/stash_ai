"""The small-face cap limits reference authority, never the detection or query."""
import json
import sqlite3
from types import SimpleNamespace

import pytest

from stash_ai.recognition import admission_report, pose_policy
from stash_ai.recognition.clustering import matching_policy
from stash_ai.recognition.config import load
from stash_ai.recognition.database import FaceDatabase
from stash_ai.recognition.face_evidence_review import review_policy
from stash_ai.recognition.rebuild import rebuild_selected
from stash_ai.recognition.scanning import scan_identity
from tests.test_recognition_clustering import scan, setup
from tests.test_recognition_pose_policy import FRONT, membership


@pytest.mark.parametrize('pixels,pose,maximum,cap,expected', [
    (31.0093, .345, .612169, .5, True),
    (31.3584, .552, .612169, .5, False),
    (31.9999, .5, .61, .5, True),
    (31.9999, .50001, .61, .5, False),
    (32, .551, .61, .5, True),
    (33, .62, .61, .5, False),
    (31, .45, .4, .5, False),
    (31, .61, .61, None, True),
    (31, .61, None, .5, True),
    (31, .01, .61, 0., False),
    (31, None, .61, .5, False),
    (31, True, .61, .5, False),
    (None, .55, .61, .5, True),
    ('31', .55, .61, .5, True),
])
def test_sql_and_python_use_the_same_interval(pixels, pose, maximum, cap, expected):
    policy = dict(max_anchor_pose_deviation=maximum, small_anchor_max_pose_deviation=cap)
    quality = dict(pixels=pixels, pose_deviation=pose)
    assert pose_policy.is_anchor(quality, policy) is expected
    assert pose_policy.is_anchor(json.dumps(quality), policy) is expected
    assert pose_policy.query_allows(quality, policy)
    sql = f"SELECT {pose_policy.anchor_sql('o', policy)}, {pose_policy.auxiliary_sql('o', policy)}"
    db = sqlite3.connect(':memory:')
    try:
        assert db.execute(sql + ' FROM (SELECT ? AS quality) o', (json.dumps(quality),)).fetchone() == (
            expected, not expected)
    finally:
        db.close()


def test_v2_limit_explained_and_replayed_without_rescanning(tmp_path):
    path = tmp_path / 'rule.yml'
    def read(cap):
        path.write_text('version: 2\nface:\n  quality: {min_face_pixels: 30, max_pose_deviation: null}\n'
                        'matching:\n  face:\n    anchors:\n      quality:\n        max_pose_deviation: 0.61\n'
                        f'        small_face_max_pose_deviation: {cap}\n')
        return load(path)
    config, baseline = read(.5), read('null')
    assert scan_identity(config, 'ns') == scan_identity(baseline, 'ns')
    assert matching_policy(config) != matching_policy(baseline)
    assert review_policy(config.data['clustering']) != review_policy(baseline.data['clustering'])
    report = admission_report.face(dict(pixels=31.5, pose_deviation=.55), [], config,
                                   SimpleNamespace(resolve=lambda *_: (config, 'test')), 'id')
    gate, = [c for group in report['groups'] for c in group['checks']
             if c['yaml_parameter'] == 'matching.face.anchors.quality.small_face_max_pose_deviation']
    assert gate['status'] == 'fail' and gate['threshold'] == .5
    with pytest.raises(ValueError, match='small_face_max_pose_deviation'):
        read('1.01')


def test_existing_config_demotes_only_small_oblique_face_to_auxiliary(tmp_path):
    config = setup(tmp_path, {'max_anchor_pose_deviation': .61})
    with FaceDatabase(config.database) as state:
        identifier, _ = scan(state, config, '1', [FRONT]*4, count=4)
        state.connection.execute(
            "UPDATE observations SET quality=json_set(quality,'$.pose_deviation',0.55,"
            "'$.pixels', CASE WHEN cue=3 THEN 31.36 ELSE 32 END)")
        state.connection.commit()
        rebuild_selected(state, [dict(scene='1', scan=identifier)], config)
        decisions = membership(state, identifier)
        assert len(decisions) == 4 and len({r['person'] for r in decisions}) == 1
        assert all(r['status'] == 'accepted' for r in decisions)
        assert [r['cue'] for r in decisions if json.loads(r['payload'])['reason'] == 'auxiliary_identity'] == [3]


def test_solver_identifies_only_the_pose_limits_blocking_each_face(tmp_path):
    from stash_ai.recognition.merge_solver_feedback import quality_feedback
    from stash_ai.recognition.merge_solver_domains import registry
    config = setup(tmp_path, {'max_anchor_pose_deviation': .6})
    small = 'clustering.small_anchor_max_pose_deviation'
    regular = 'clustering.max_anchor_pose_deviation'
    assert small in registry(config)
    db = sqlite3.connect(':memory:')
    db.row_factory = sqlite3.Row
    try:
        db.execute('CREATE TABLE observations (id TEXT, quality TEXT)')
        for oid, pixels, pose in [('a', 31, .55), ('b', 31, .7), ('c', 32, .7)]:
            db.execute('INSERT INTO observations VALUES(?, ?)', (oid, json.dumps(dict(pixels=pixels, pose_deviation=pose))))
        goals = dict(groups=[dict(members=[dict(observations=[dict(id=k) for k in 'abc'])])])
        feedback = quality_feedback(db, config, goals)
        assert {v['observation']: v['patch'] for v in feedback['observations']} == {
            'a': {small: .55}, 'b': {regular: .7, small: .7}, 'c': {regular: .7}}
    finally:
        db.close()


@pytest.mark.parametrize('maximum,cap,active', [(.6, .5, True), (.6, None, False), (None, .5, False)])
def test_solver_quality_probes_only_relax_enabled_pose_gates(tmp_path, maximum, cap, active):
    from stash_ai.recognition.merge_solver import measured_options
    from stash_ai.recognition.merge_solver_profiles import admission, relaxed_quality
    config = setup(tmp_path, dict(max_anchor_pose_deviation=maximum, small_anchor_max_pose_deviation=cap))
    small = 'clustering.small_anchor_max_pose_deviation'
    with FaceDatabase(config.database) as state:
        options = measured_options(state.connection, config, dict(namespace='ns', scope='scope', groups=[]))
    assert (small in options) == active
    assert (small in admission(config)) == active
    feedback = dict(quality=[dict(patch={small: .55})])
    assert relaxed_quality(config, feedback) == ({small: .55} if active else {})

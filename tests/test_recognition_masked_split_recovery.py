"""Parity of recovered encoder measurements through face admission, replay and inspection."""
from copy import deepcopy
import json
import sqlite3

import pytest

from stash_ai.recognition.admission_report import sharpness_checks
from stash_ai.recognition.config import defaults, effective_data
from stash_ai.recognition.config_layout import v2_document
from stash_ai.recognition.model_input_quality import faces
from stash_ai.recognition.pose_policy import compact_quality, quality_allows, quality_sql
from stash_ai.recognition.sharpness_gates import failure
from stash_ai.recognition.sharpness_recovery import MODE
from tests.test_recognition_face_edge_retry import encoder_input, head


@pytest.fixture(scope='module')
def recovered():
    gray, mask = head('spiral-entry', 1)
    mask[62:] = False
    record, = faces([encoder_input(gray)], mask[None])
    assert record['face_edge_retry']['reason'] == 'estimated'
    return record


def passes_sql(db, grouping, raw):
    return db.execute('SELECT '+quality_sql('o', grouping, anchor=True)+' FROM (SELECT ? AS quality) o',
                      (raw,)).fetchone()[0]


def test_recovered_gate_at_exact_boundary_and_inspector(recovered):
    retry = recovered['face_edge_retry']
    settings = dict(sharpness_mode=MODE, min_sharpness=100, min_focus_sharpness=retry['focus_sharpness'],
                    min_motion_sharpness=retry['motion_sharpness'])
    assert failure(recovered, settings) is None
    assert failure(recovered, dict(settings, sharpness_mode='split')) == 'sharpness'
    rows = sharpness_checks(recovered, settings, 'detection.')
    assert [row['measured'] for row in rows] == [retry['focus_sharpness'], retry['motion_sharpness']]
    assert all('four-direction face retry' in row['note'] for row in rows)
    grouping = dict(anchor_sharpness_mode=MODE, anchor_min_motion_sharpness=retry['motion_sharpness'],
                    min_anchor_sharpness=100)
    with sqlite3.connect(':memory:') as db:
        raw = json.dumps(recovered)
        compact = compact_quality(raw)
        assert 'preview_png' not in compact
        for threshold, passes in [(retry['motion_sharpness'], True), (retry['motion_sharpness']+.001, False)]:
            grouping['anchor_min_motion_sharpness'] = threshold
            for record in (raw, compact):
                assert quality_allows(record, grouping, anchor=True) is passes
                assert bool(passes_sql(db, grouping, record)) is passes


@pytest.mark.parametrize('bad', [
    {'reason': 'invalid_spread'}, {'fit_residual': .30}, {'motion_sharpness': True},
    {'edge_counts': [8, 8, 7, 8]}, {'tile_counts': [3, 2, 2]}, {'method': 'old'},
])
def test_partial_or_malformed_retained_retry_keeps_fallback(recovered, bad):
    record = deepcopy(recovered)
    record['face_edge_retry'].update(bad)
    settings = dict(sharpness_mode=MODE, min_sharpness=100)
    assert failure(record, settings) == 'sharpness'
    grouping = dict(anchor_sharpness_mode=MODE, min_anchor_sharpness=100)
    with sqlite3.connect(':memory:') as db:
        for raw in (json.dumps(record), compact_quality(json.dumps(record))):
            assert not passes_sql(db, grouping, raw)


def test_primary_has_precedence_and_old_rows_keep_fallback(recovered):
    quality = dict(recovered, sharpness_confidence=.95, motion_sharpness=11, focus_sharpness=12)
    settings = dict(sharpness_mode=MODE, min_motion_sharpness=80)
    assert failure(quality, settings) == 'motion_sharpness'
    assert failure({'sharpness': 5}, dict(settings, min_sharpness=6)) == 'sharpness'
    grouping = dict(anchor_sharpness_mode=MODE, anchor_min_motion_sharpness=80, min_anchor_sharpness=6)
    with sqlite3.connect(':memory:') as db:
        assert not passes_sql(db, grouping, json.dumps(quality))
        assert not passes_sql(db, grouping, '{"sharpness":5}')


def test_retry_mode_is_face_only_and_round_trips():
    config = v2_document(defaults())
    for scope in (config['face']['quality'], config['matching']['face']['samples']['minimum'],
                  config['matching']['face']['anchors']['quality']):
        scope['sharpness_mode'] = MODE
    _, loaded = effective_data(config)
    assert loaded['clustering']['anchor_sharpness_mode'] == MODE
    config['body']['collection']['sharpness_mode'] = MODE
    with pytest.raises(ValueError, match='sharpness_mode'):
        effective_data(config)


def test_solver_feedback_and_bounds_use_the_measurement_for_each_face_role(tmp_path, recovered):
    from stash_ai.recognition.merge_report_policy import patched
    from stash_ai.recognition.merge_solver_feedback import quality_feedback
    from stash_ai.recognition.solver_sharpness import with_measured_floors
    from stash_ai.recognition.threshold_boundaries import at_or_below
    from tests.test_recognition_role_visibility import configured

    key = 'clustering.anchor_min_motion_sharpness'
    query_key = 'clustering.auxiliary_min_motion_sharpness'
    cfg = patched(configured(tmp_path), {key: 100., query_key: 100., 'clustering.anchor_sharpness_mode': MODE,
                                         'clustering.auxiliary_sharpness_mode': 'split'})
    goals = {'groups': [{'members': [{'observations': [{'id':'face', 'scan':'scan'}]}]}]}
    with sqlite3.connect(':memory:') as db:
        db.row_factory = sqlite3.Row
        db.execute('CREATE TABLE observations(id, quality, rejected)')
        db.execute('INSERT INTO observations VALUES (?,?,NULL)', ('face', json.dumps(recovered)))
        bounded = with_measured_floors(cfg, db, goals, [{'id':'scan'}])
        feedback = quality_feedback(db, cfg, goals)['observations'][0]['patch']
    score = recovered['face_edge_retry']['motion_sharpness']
    assert feedback[key] == score and query_key not in feedback
    assert dict(bounded.solver_sharpness_floors)[key] == at_or_below(score)
    assert dict(bounded.solver_sharpness_floors)[query_key] == 100.


def test_alignment_audit_waits_for_semantic_mask_before_split(tmp_path, monkeypatch, recovered):
    from stash_ai.recognition import alignment_audit
    from stash_ai.recognition.merge_report_policy import patched
    from stash_ai.recognition.visibility import CONTRACT_ID
    from tests.test_recognition_alignment_audit import config, Detector, _AuditFrames

    cfg = patched(config(tmp_path), {'detection.sharpness_mode':MODE, 'detection.min_motion_sharpness':1.,
                                     'detection.min_visible_face_fraction':.5})
    original = alignment_audit.assess
    def ellipse(*args, **kwargs):
        return dict(original(*args, **kwargs), sharpness_confidence=1., focus_sharpness=0., motion_sharpness=0.)

    class MaskVisibility:
        def measure(self, image, face):
            return dict(recovered, visibility={'contract': CONTRACT_ID}, visible_face_fraction=1.)

    monkeypatch.setattr(alignment_audit, 'assess', ellipse)
    result = alignment_audit.audit_scene(_AuditFrames(1), Detector(), cfg, '1', tmp_path, visibility=MaskVisibility())
    assert result['sampled_faces'] == 1

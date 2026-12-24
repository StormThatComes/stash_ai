"""Diagnostic labels must agree across Inspect and reports without changing admission."""
from collections import Counter
from dataclasses import replace
import json
import sqlite3

import pytest

from stash_ai.recognition import admission_report, body_diagnostics as diag, kim_policy
from stash_ai.recognition.body_observations import contract
from stash_ai.recognition.config import plain
from stash_ai.recognition.database import FaceDatabase
from stash_ai.recognition.inspection_search import SearchReader
from stash_ai.recognition.models import namespace
from stash_ai.recognition.scanning import scan_identity
from stash_ai.recognition.scene_inspection import SceneReader, UnassignedReader
from stash_ai.recognition.unassigned_inspection import ScopeUnassignedReader
from tests.test_recognition_identity_inspector import scene_fixture
from tests.test_recognition_kim_blur import record


def geometry(*indices):
    points = [[-1, -1] for _ in range(17)]
    for index in indices:
        points[index] = [32, 32 + index]
    return dict(bounds=[10, 10, 200, 200], keypoints=points)


@pytest.mark.parametrize('raw,failures,count,status,expected,subreason', [
    (diag.KIM, [diag.KIM, diag.POINTS_FAILURE, diag.SIZE_FAILURE], 0, 'mask_unavailable',
     diag.INSUFFICIENT, 'no_pose_evidence'),
    (diag.KIM, [diag.KIM, diag.OVERLAP, diag.POINTS_FAILURE], 2, 'mask_unavailable',
     diag.INSUFFICIENT, 'insufficient_keypoints'),
    (diag.KIM, [diag.SIZE_FAILURE, diag.KIM], 8, 'mask_unavailable', diag.INSUFFICIENT, 'insufficient_pixels'),
    (diag.KIM, [diag.KIM, diag.OVERLAP], 8, 'mask_unavailable', diag.OVERLAP, None),
    (diag.KIM, [diag.KIM, diag.AMBIGUOUS], 8, 'mask_unavailable', diag.AMBIGUOUS, None),
    (diag.KIM, [diag.KIM], 8, 'mask_unavailable', diag.MASK, None),
    (diag.SHARPNESS, [diag.SHARPNESS], 8, None, diag.MASK, None),
    (diag.POINTS_FAILURE, None, None, None, diag.INSUFFICIENT, 'insufficient_keypoints'),
    (diag.SIZE_FAILURE, None, None, None, diag.INSUFFICIENT, 'insufficient_pixels'),
    (diag.KIM, None, 0, 'mask_unavailable', diag.KIM, None),
    (diag.KIM, [], 0, 'mask_unavailable', diag.KIM, None),
    (diag.KIM, [diag.POINTS_FAILURE], 0, 'mask_unavailable', diag.KIM, None),
    (diag.KIM, [diag.KIM, 'person_mask_conflict'], 6, 'mask_unavailable', diag.KIM, None),
    (diag.KIM, [diag.KIM, {}], 0, 'mask_unavailable', diag.KIM, None),
    (diag.KIM, [diag.KIM, diag.POINTS_FAILURE], 0, 'model_unavailable', diag.KIM, None),
    (diag.KIM, [diag.KIM], 0, 'invalid_probabilities', diag.KIM, None),
    ('person_kim_motion', [diag.POINTS_FAILURE], 0, 'measured', 'person_kim_motion', None),
    (None, [], 0, None, None, None),
])
def test_sql_and_export_use_the_same_recorded_evidence(raw, failures, count, status, expected, subreason):
    quality = dict(collection_failures=failures, keypoints=count, kim_blur=dict(status=status))
    projected = diag.diagnosis(raw, quality, {}, linked=False)
    assert (projected['primary'], projected['subreason']) == (expected, subreason)
    db = sqlite3.connect(':memory:')
    try:
        diag.register(db)
        state, reason = diag.display_sql('o.rejected', 'NULL')
        sql = f'SELECT {state}, {reason} FROM (SELECT ? AS rejected, ? AS quality) o'
        assert db.execute(sql, (raw, json.dumps(dict(quality=quality)))).fetchone() == (expected, subreason)
        assert db.execute(sql, (diag.KIM, '{broken')).fetchone() == (diag.KIM, None)
    finally:
        db.close()


@pytest.mark.parametrize('indices,expected', [
    ([11, 13, 15], 'single_limb_only'), ([7, 9], 'single_limb_only'),
    ([0, 1, 2], 'insufficient_anatomical_coverage'), ([13, 14, 15], 'insufficient_anatomical_coverage'),
    ([5, 6, 11], None), ([0, 5], None), ([13], None), ([], None),
])
def test_anatomy_is_review_only_and_requires_no_face_link(indices, expected):
    pose = geometry(*indices)
    pose['keypoints'][4] = [200, 70]  # Outside the half-open crop.
    assert diag.diagnosis(None, {}, pose, linked=False) == dict(
        primary=None, subreason=None, flags=[expected] if expected else [])
    assert not diag.diagnosis(None, {}, pose, linked=True)['flags']
    pose['keypoints'][0] = [float('nan'), 0]
    assert not diag.diagnosis(None, {}, pose, linked=False)['flags']
    assert not diag.diagnosis(None, {}, {'keypoints': []}, linked=False)['flags']


@pytest.mark.parametrize('points,pixels,expected', [
    (0, 0, diag.INSUFFICIENT), (8, 0, diag.MASK), (8, 2400, 'person_sharpness'),
])
def test_missing_mask_without_kim_is_distinct_from_measured_low_sharpness(points, pixels, expected):
    from stash_ai.recognition.body_collection import _collection_record
    from stash_ai.recognition.body_observations import defaults
    settings = dict(defaults(), measure_kim_blur=False, min_sharpness=5, sharpness_mode='legacy')
    quality = _collection_record(dict(width=180, height=180, keypoints=points, overlap=0,
                                      sharpness=1 if pixels else 0, sharpness_pixels=pixels,
                                      sharpness_method='sam_mask' if pixels else 'unavailable'), settings)
    failures = quality['collection_failures']
    raw = failures[0]
    original = list(failures)
    assert diag.diagnosis(raw, quality, {}, linked=False)['primary'] == expected
    assert quality['collection_failures'] == original
    assert raw == ('person_sharpness' if pixels else diag.SHARPNESS)


def test_unmeasured_kim_fails_only_the_requirement_and_preserves_measured_failures():
    settings = dict(measure_kim_blur=True, max_kim_blur=.4, max_kim_motion=.3, max_kim_defocus=.1)
    for value in (None, {'status': 'mask_unavailable'}, record(sharp=None)):
        checks = admission_report.kim_checks(dict(kim_blur=value), settings, 'detection.')
        assert [c['status'] for c in checks] == ['fail'] + ['not_evaluated'] * 3
        assert all(c['margin'] is None and c['parameter_requirement'] is None for c in checks)
        assert kim_policy.failure(value, settings) == 'kim_blur_unavailable'
    checks = admission_report.kim_checks(dict(kim_blur=record()), settings, 'detection.')
    assert [c['status'] for c in checks] == ['pass', 'fail', 'fail', 'fail']
    assert diag.diagnosis('person_kim_blur', dict(kim_blur=record()), None, linked=False,
                          collection=settings)['primary'] == 'person_kim_motion'
    assert [c['status'] for c in admission_report.kim_checks({}, kim_policy.DEFAULTS, '')] == [
        'fail', 'disabled', 'disabled', 'disabled']


@pytest.fixture
def samples(tmp_path):
    config, _ = scene_fixture(tmp_path)
    config = replace(config, data=plain(config.data))
    config.data['sapiensid']['enabled'] = True
    config.data['sapiensid']['collection'].update(enabled=True, measure_kim_blur=True, max_kim_motion=.3,
                                                max_kim_defocus=.1, max_kim_blur=.4)
    with FaceDatabase(config.database) as database, database.connection as db:
        db.execute('UPDATE scans SET policy_sha=?', (scan_identity(config, namespace(config)),))
        db.execute('UPDATE body_observations SET contract=?', (contract(config),))
        template = dict(db.execute("SELECT * FROM body_observations WHERE id='rejected-body'").fetchone())
        db.execute("UPDATE body_observations SET geometry=? WHERE id='accepted-body'",
                   (json.dumps(geometry(11, 13, 15)),))
        db.execute("UPDATE body_observations SET rejected='person_pixels' WHERE id='rejected-body'")
        for cue, (name, points, extra) in enumerate((
                ('empty', [], [diag.POINTS_FAILURE, diag.SIZE_FAILURE]),
                ('leg', [13, 15], [diag.POINTS_FAILURE]),
                ('mask', [0, 5, 6, 11, 12], []),
                ('overlap', [0, 5, 6, 11, 12], [diag.OVERLAP])), 1):
            q = dict(collection_failures=[*extra, diag.KIM], keypoints=len(points), width=42 if cue == 1 else 190,
                     height=190, kim_blur={'status': 'mask_unavailable'}, rf_quality={'reason': 'no_match'})
            row = dict(template, id=name, cue=cue, rejected=diag.KIM, geometry=json.dumps(geometry(*points)),
                       quality=json.dumps(dict(quality=q, identity_rejection=diag.KIM)))
            db.execute('INSERT INTO body_observations VALUES ('+','.join('?' for _ in row)+')', tuple(row.values()))
    return config, template['scan']


def test_inspect_search_groups_and_filters_before_paging(samples, monkeypatch):
    from stash_ai.recognition import unassigned_inspection, inspection_diagnostics
    from stash_ai.recognition.identity_window import describe_diagnostics
    config, _ = samples
    before = config.database.read_bytes()
    scene = SceneReader(config, '2')
    catalogue = scene.catalogue()
    reader = UnassignedReader(config, catalogue['scan'])
    scope = ScopeUnassignedReader(config)
    for groups in (catalogue['unassigned_groups'], scope.groups()[1]):
        group = next(g for g in groups if g['state'] == diag.INSUFFICIENT)
        assert group['count'] == 3
        assert {r['reason']: r['count'] for r in group['reasons']} == dict.fromkeys(diag.SUPPORT, 1)
    for view in (scope, reader):
        rows, more = view.page(state=diag.INSUFFICIENT, reason='no_pose_evidence')
        assert not more and [r['id'] for r in rows] == ['empty']
        assert rows[0]['retained_rejection'] == diag.KIM
        assert view.page(state=diag.MASK)[0][0]['id'] == 'mask'
    detail = reader.detail('body', 'empty', pixels=False)
    assert detail['retained_rejection'] == diag.KIM and detail['rejection'] == diag.INSUFFICIENT
    assert detail['admission']['diagnosis']['flags'] == ['no_pose_evidence', 'insufficient_pixels']
    assert detail['admission']['diagnosis']['kim_status'] == 'mask_unavailable'
    assert diag.KIM in describe_diagnostics(detail) and 'no_match' in describe_diagnostics(detail)
    assert inspection_diagnostics.stages(detail)[0]['label'] == 'Body diagnosis'
    summary = inspection_diagnostics.unassigned_summary(scene)
    assert summary['body_evidence'] == dict(no_pose_evidence=1, insufficient_keypoints=1,
                                            insufficient_pixels=2, single_limb_only=1)
    caps = [r for r in summary['gates'] if r['kind'] == 'body' and 'max_kim_' in r['parameter']]
    assert len(caps) == 3 and all(c['counts']['not_evaluated'] and not c['counts']['fail'] for c in caps)
    assert reader.detail('body', 'rejected-body', pixels=False)['admission']['diagnosis']['subreason'] == 'insufficient_pixels'
    assert [r['id'] for r in SearchReader(scene, dict(reason='insufficient_keypoints')).iter_rows()] == ['leg']
    matches = SearchReader(scene, dict(evidence='single_limb_only'))
    rows, _ = matches.page()
    assert [r['id'] for r in rows] == ['accepted-body', 'leg']
    assert matches.owner(rows[0]).detail('body', 'accepted-body', pixels=False)['admission']['diagnosis'] == dict(
        primary=None, subreason=None, flags=['single_limb_only'])
    filtered = ScopeUnassignedReader(config, metric='missing', evidence='single_limb_only')
    assert [r['id'] for r in filtered.page()[0]] == ['leg']
    monkeypatch.setattr(unassigned_inspection, 'PAGE_SIZE', 1)
    filtered = ScopeUnassignedReader(config, evidence='insufficient_pixels')
    assert filtered.groups()[1][0]['count'] == 2
    assert filtered.page()[1] and filtered.page(offset=1)[0][0]['id'] == 'empty'
    assert not filtered.page(offset=1)[1]
    assert config.database.read_bytes() == before


def test_report_preserves_raw_failures_and_separates_review_counts(samples):
    from stash_ai.recognition.body_reports import report
    from stash_ai.recognition.fragmentation_records import Records, obs, tally
    from stash_ai.recognition.inspection_runtime import open_readonly
    from contextlib import closing
    config, scan_id = samples
    before = config.database.read_bytes()
    with closing(open_readonly(config.database)) as db:
        scan = dict(db.execute('SELECT * FROM scans WHERE id=?', (scan_id,)).fetchone())
        exporter = Records(db, config, scan['scope'], scan['namespace'])
        bodies = {r['id']: r for r in exporter.bodies(scan)}
        by_scene = report(db, config, [scan_id])
        assert by_scene['rejection_diagnoses'] == {diag.INSUFFICIENT: 3, diag.MASK: 1, diag.OVERLAP: 1}
        assert by_scene['body_rejection_details']['single_limb_only'] == 1
        assert by_scene['rejected'] == 5
    leg = bodies[obs('leg')]
    assert leg['rejection'] == diag.KIM
    assert leg['quality']['collection_failures'] == [diag.POINTS_FAILURE, diag.KIM]
    assert leg['diagnosis'] == dict(primary=diag.INSUFFICIENT, subreason='insufficient_keypoints',
                                    flags=['insufficient_keypoints', 'single_limb_only'])
    assert bodies[obs('accepted-body')]['member']
    assert bodies[obs('accepted-body')]['diagnosis']['primary'] is None
    caps = [c[0] for group in leg['gates'].values() for name, c in group['checks'].items() if 'max_kim_' in name]
    assert caps == ['not_evaluated'] * 3
    totals = {}
    for body in bodies.values():
        tally(totals, body)
    body = totals['body']
    assert body['rejected.' + diag.KIM] == body['kim.mask_unavailable'] == 4
    assert body['diagnosis.' + diag.INSUFFICIENT] == 3
    assert body['evidence.single_limb_only'] == 2  # Includes the accepted crop.
    assert sum(v for k, v in body.items() if k.startswith('diagnosis.')) == 5
    assert config.database.read_bytes() == before


def test_rejection_totals_and_details_are_cached_and_invalidated_together(samples):
    from stash_ai.recognition.rejection_summary import summary
    from stash_ai.recognition.run_diagnostics import body_details
    config, scan = samples
    expected = {diag.INSUFFICIENT: 3, diag.MASK: 1, diag.OVERLAP: 1}
    with FaceDatabase(config.database) as database:
        db = database.connection
        for _ in range(2):
            details = Counter()
            assert summary(db, scan, config, body_details=details)['body'] == expected
            assert details == dict(no_pose_evidence=1, insufficient_keypoints=1, insufficient_pixels=2,
                                   single_limb_only=1, mask_unavailable=4)
            assert body_details(dict(body_rejection_details=dict(details, untrusted_label=23))) == details
        db.execute("UPDATE body_observations SET quality='{}', geometry='{}' WHERE id='leg'")
        changed = Counter()
        counts = summary(db, scan, config, body_details=changed)['body']
        assert counts == {**expected, diag.INSUFFICIENT: 2, diag.KIM: 1}
        assert 'single_limb_only' not in changed and changed['mask_unavailable'] == 3
        db.rollback()
        assert summary(db, scan, config)['body'] == expected

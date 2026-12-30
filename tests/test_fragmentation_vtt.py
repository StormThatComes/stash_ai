"""The VTT views must work with just retained measurements and no source imagery."""
import base64
import json
from zipfile import ZipFile
import zlib

import numpy as np
import pytest

from stash_ai.recognition.database import FaceDatabase, encoded
from stash_ai.recognition.fragmentation_records import obs, person
from stash_ai.recognition.fragmentation_review import export
from stash_ai.recognition.fragmentation_vtt import _body, _face, _mask
from stash_ai.recognition.goal_builder_catalogue import Catalogue
from stash_ai.recognition.goal_builder_plan import Plan
from tests.test_fragmentation_heads import FACE, geometry
from tests.test_recognition_fragmentation_review import command, main
from tests.test_recognition_goal_builder import masked_fixture


def frames(archive, scene):
    html = archive.read(f'vtt/scene-{scene}.html')
    return json.loads(html.split(b'<script id="frames" type="application/json">')[1].split(b'</script>')[0])


def test_diagrams_use_only_projected_data_and_exact_cue_space(tmp_path, monkeypatch):
    cfg, faces, bodies, people = masked_fixture(tmp_path)
    pose = dict(geometry(), score=.86, keypoint_scores=[.77]*17, keypoint_presence=[.91]*17,
                keypoint_visibility=[.82]*17, keypoint_states=['measured']*17, future_field='PRIVATE')
    pose['pose_refinement'].update(detector_bounds=[101, 205, 215, 438], prompt_points=[[123,232]],
                                  negative_points=[[212,300]], encoder_mask='PRIVATE', future_data=87878787)
    pose['pose_refinement']['rf_pose']['pose_ownership'] = dict(
        withheld=[8, 20, 12], pixels=[[181,315], [105,330], [-1,-1]], private='PRIVATE')
    source = 'https://PRIVATE/secret.jpg</script><img src=x>'
    manifest = dict(cues=[[i, i+1, source, [12345, 65432, 500, 450]] for i in range(4)],
                    source_cues=[1, 7, 9, 12], sheets=[[source, 'PRIVATE_DIGEST']])
    with FaceDatabase(cfg.database) as state, state.connection as db:
        db.execute("UPDATE scans SET manifest=?,cursor=4,total=4 WHERE scene='1'", (encoded(manifest),))
        db.execute('UPDATE observations SET geometry=?,source=?,rect=? WHERE id=?',
                   (encoded(FACE), source, encoded([12345,65432,20,25]), faces[0]))
        db.execute('UPDATE body_observations SET geometry=? WHERE id=?', (encoded(pose), bodies[0][0]))
        db.execute("UPDATE body_observations SET quality=json_set(quality,'$.mask_replay','verified') WHERE id=?",
                   (bodies[0][1],))
        crops = [r[0] for r in db.execute('SELECT crop FROM observations UNION SELECT crop FROM body_observations') if r[0]]
    monkeypatch.setattr('PIL.Image.open', lambda *a, **k: pytest.fail('must not decode a crop or source frame'))
    monkeypatch.setattr('stash_ai.recognition.models.load_backend', lambda *a, **k: pytest.fail('offline only'))
    plan = Plan()
    group = plan.add_members(['900','901'])
    plan.label(group, 'exclude', [faces[0]])
    before = cfg.database.read_bytes()
    path = tmp_path/'diagrams.zip'
    summary = export(cfg, Catalogue(cfg).context, plan, path)
    assert before == cfg.database.read_bytes()
    with ZipFile(path) as archive:
        assert archive.testzip() is None
        html = archive.read('vtt/scene-1.html')
        assert b"default-src 'none'" in html and b'<canvas' in html and b'vtt/scene-1.html' in archive.read('vtt.html')
        assert summary['vtt']['index'] == 'vtt.html' and summary['vtt']['masks'] == 3
        assert json.loads(archive.read('scenes.json'))[0]['vtt']['file'] == 'vtt/scene-1.html'
        data = b''.join(archive.read(k) for k in archive.namelist())
        for value in (b'PRIVATE', b'87878787', b'12345,65432', b'http://', b'https://', b'data:image',
                      b'base64', b'<img', b'encoder_mask', b'future_field', *crops, *map(base64.b64encode, crops),
                      *(k.encode() for k in [*faces, *bodies[0], *people])):
            assert value not in data
        f0, f1, f2, f3 = frames(archive, 1)
        assert f0['size'] == [500,450] and f0['source_cue'] == 1 and f0['end'] == 1
        face, body = f0['faces'][0], f0['bodies'][0]
        assert face['id'] == body['face'] == obs(faces[0]) and body['id'] == obs(bodies[0][0])
        assert body['member'] == face['member'] == person(people[0])
        assert face['excluded'] == body['excluded'] == [0] and f1['faces'][0]['group'] == 0
        assert face['box'] == [115,210,155,254] and face['landmarks'][2] == [135,234] and face['score'] == .99
        assert body['box'] == [100,200,220,440] and body['detector_box'] == [101,205,215,438]
        assert body['first_pass'] == body['keypoints'] == [None]*5+[[112,268],[152,268]]+[None]*10
        assert body['withheld'] == [[8,[181,315]]]
        assert body['scores'][5] == .77 and body['visibility'][6] == .82 and body['presence'][2] == .91
        assert body['prompt_points'] == [[123,232]] and body['negative_points'] == [[212,300]]
        assert body['mask'] == dict(status='recorded', pixels=14400, runs=[0]+[60,60]*240)
        assert f1['bodies'][0]['mask']['status'] == 'replayed'
        assert f2['bodies'][0]['mask'] == dict(status='not_retained')
        assert f3['cue'] == 3 and not f3['faces'] and not f3['bodies']
        assert frames(archive, 2)[1]['bodies'][0]['mask'] == dict(status='unreadable')


def test_latest_run_keeps_competitors_and_withheld_samples_without_linking_times(tmp_path):
    cfg, faces, bodies, _ = masked_fixture(tmp_path)
    with FaceDatabase(cfg.database) as state:
        db = state.connection
        scan = db.execute("SELECT id FROM scans WHERE scene='1'").fetchone()[0]
        with db:
            db.execute("UPDATE body_observations SET scan=?,face=NULL,rejected='person_keypoints' WHERE id=?",
                       (scan,bodies[1][0]))
            db.execute("UPDATE body_members SET status='withheld',person=NULL WHERE observation=?", (bodies[1][0],))
            db.execute("UPDATE observations SET seconds=.5,geometry=?,rect='[960,480,500,450]' WHERE id=?",
                       (encoded(FACE),faces[0]))
        run = state.start_run('scope', ['1'], cfg.snapshot())
        state.progress(run, 'rebuild', dict(selection=[dict(scan=scan, scene='1')]))
        state.finish_run(run, 'success', {})
    output = tmp_path/'latest.zip'
    export(cfg, Catalogue(cfg).context, None, output)
    with ZipFile(output) as archive:
        assert 'vtt/scene-2.html' not in archive.namelist()
        first, later, *_ = frames(archive, 1)
        assert first['cue'] == later['cue'] == 0 and not first['faces'] and not later['bodies']
        assert first['estimated'] and first['size'] == [220,440] and later['size'] == [500,450]
        assert len(first['bodies']) == 2 and later['faces'][0]['id'] == obs(faces[0])
        rival = next(b for b in first['bodies'] if not b['face'])
        assert rival['rejection'] == 'person_keypoints' and rival['status'] == 'withheld'
        assert rival['member'] is None and rival['mask']['pixels'] == 14400


def test_hybrid_only_pose(tmp_path):
    from tests.test_recognition_merge_solver_hybrid import prepared
    cfg, _ = prepared(tmp_path, [[1.,0.],[.96,.28]], [[1.,0.],[.8,.6]])
    with FaceDatabase(cfg.database) as state, state.connection as db:
        db.execute("UPDATE person_evidence SET metadata=json_set(metadata,'$.person',json(?))", (encoded(geometry()),))
    plan = Plan()
    plan.add_members(['900','901'])
    output = tmp_path/'hybrid.zip'
    export(cfg, Catalogue(cfg).context, plan, output)
    with ZipFile(output) as archive:
        frame = frames(archive, 1)[0]
        body, = frame['bodies']
        assert body['associated'] and body['face'] == frame['faces'][0]['id'] and body['keypoints'][5] == [112,268]


def test_cli_can_still_write_the_original_json_archive(tmp_path):
    from tests.test_recognition_merge_report import seeded
    cfg, _ = seeded(tmp_path)
    plan = Plan()
    plan.add_members(['900','901'])
    draft, plain = tmp_path/'draft.json', tmp_path/'plain.zip'
    plan.save(draft, Catalogue(cfg).context)
    assert main(command(cfg, plain)+['--draft',str(draft),'--no-vtt']) == 0
    with ZipFile(plain) as archive:
        assert 'vtt' not in json.loads(archive.read('summary.json'))
        assert all(name.endswith(('.json','.jsonl')) for name in archive.namelist())


@pytest.mark.parametrize('bits', [[0,0,1,1,0,1,0,1,1], [1]*9, [1,0,0,0,1,1,0,0,0]])
def test_crop_local_mask_runs_preserve_row_crossings_and_partial_bytes(bits):
    box = [10, 11, 13, 14]
    payload = zlib.compress(np.packbits(bits).tobytes())
    result = _mask(payload, box, {}, None)
    assert np.repeat(np.arange(len(result['runs']))%2, result['runs']).tolist() == bits
    assert _mask(payload, box, dict(bounds=[0,0,3,3]), None) == dict(status='invalid_crop')
    assert _mask(payload, box, dict(mask_conflict=True), None) == dict(status='invalid_or_contested')
    assert _mask(payload+b'PRIVATE', box, {}, None) == dict(status='unreadable')


def test_malformed_or_absent_measurements_never_become_points_or_extra_fields():
    face = _face([0,1,20,24]+[-1]*10+[.99])
    assert face['landmarks'] == [None]*5
    bad = [None, [-1,-1], [True,2], [1,float('inf')], [2,3,4], ['private',2]]+[None]*11
    body = _body(dict(keypoints=bad, bounds=['a',1,2,3], pose_refinement=dict(prompt_points=bad),
                      keypoint_states=['private']*17, keypoint_visibility=['private']*17))
    assert body['keypoints'] == body['visibility'] == body['states'] == [None]*17
    assert 'prompt_points' not in body and body['box'] is None


def test_partial_manifest_and_legacy_mask_schema_need_no_media_reads(tmp_path):
    import sqlite3
    from types import SimpleNamespace
    from stash_ai.recognition.fragmentation_vtt import frames as iter_frames

    cfg, _, _, _ = masked_fixture(tmp_path)
    with FaceDatabase(cfg.database) as state, state.connection as db:
        scan = db.execute("SELECT id FROM scans WHERE scene='2'").fetchone()[0]
        manifest = dict(cues=[[i,i+1,'PRIVATE',[999,888,500,450]] for i in range(5)])
        db.execute('UPDATE scans SET manifest=?,cursor=4,total=5 WHERE id=?', (encoded(manifest), scan))
        db.execute('DROP TABLE body_quality_masks')
        records = SimpleNamespace(db=db, has_body=True, associated=None, contract='new')
        def guard(action, table, column, *_):
            if action == sqlite3.SQLITE_READ and (column in ('crop','source','embedding') or table=='evidence_thumbnails'):
                return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK
        db.set_authorizer(guard)
        try:
            rows = list(iter_frames(records, dict(id=scan,cursor=4), {}, {}, False))
        finally:
            db.set_authorizer(None)
    assert [r['cue'] for r in rows] == [0,1,2,3]
    assert rows[-1]['bodies'] == []
    for row in rows[:-1]:
        body, = row['bodies']
        assert body['historical'] and body['mask'] == dict(status='not_retained')


def test_vtt_separates_raw_kim_failure_from_recorded_admission_reason(tmp_path):
    cfg, _, bodies, _ = masked_fixture(tmp_path)
    raw = 'person_kim_blur_unavailable'
    with FaceDatabase(cfg.database) as state, state.connection as db:
        for i,reason in enumerate(('person_overlap','person_keypoints',None)):
            failures = [raw] + ([reason] if reason else [])
            metadata = dict(quality=dict(collection_failures=failures,keypoints=0,private='SECRET_FIELD',
                                         kim_blur=dict(status='mask_unavailable',debug='SECRET_FIELD')))
            db.execute("UPDATE body_observations SET rejected=?,quality=? WHERE id=?",
                       (raw,encoded(metadata),bodies[0][i]))
    path = tmp_path/'explained.zip'
    plan = Plan()
    plan.add_members(['900','901'])
    export(cfg, Catalogue(cfg).context, plan, path)
    with ZipFile(path) as archive:
        rows = [f['bodies'][0] for f in frames(archive,1) if f['bodies']]
    assert [r['diagnosis'] for r in rows[:3]] == ['person_overlap','person_insufficient_evidence','person_mask_unavailable']
    assert all(r['kim_missing_mask'] and r['rejection'] == raw for r in rows[:3])
    assert rows[1]['evidence_gaps'] == ['no_pose_evidence']
    assert 'SECRET_FIELD' not in json.dumps(rows)

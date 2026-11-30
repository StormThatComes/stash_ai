"""Identity exports preserve all memberships, recorded evidence and decoded pixels."""
from contextlib import closing, contextmanager
from io import BytesIO
import json
import os
import sqlite3
import uuid

import pytest
from PIL import Image

from stash_ai.recognition.cli import main, parser
from stash_ai.recognition.clustering import matching_policy
from stash_ai.recognition.config import load
from stash_ai.recognition.database import FaceDatabase
from stash_ai.recognition.identity_report import export
from stash_ai.recognition.models import namespace
from stash_ai.recognition.scanning import scan_identity
from tests.helpers.recognition import FACE


@contextmanager
def seed_connection(path, version):
    if version is None:
        with FaceDatabase(path) as state:
            yield state.connection
        return
    from stash_ai.recognition import database
    with closing(sqlite3.connect(path)) as db:
        db.execute('PRAGMA foreign_keys=ON')
        db.executescript(getattr(database, f'SCHEMA_V{version}'))
        db.execute(f'PRAGMA application_id={database.APPLICATION_ID}')
        db.execute(f'PRAGMA user_version={version}')
        db.execute("INSERT INTO metadata VALUES ('installation', ?)", (str(uuid.uuid4()),))
        db.execute("INSERT INTO runs (id,scope,selection,config,started,status) VALUES ('old','scope','[]','{}',1,'success')")
        yield db


def seed(tmp_path, count=5, *, version=None, scope='scope'):
    path = tmp_path / 'faces.yml'
    path.write_text('version: 1\nclustering: {max_samples_per_person: 2, max_anchor_pose_deviation: 0.2}\n')
    config = load(path, database=tmp_path / 'faces.sqlite3')
    person = str(uuid.uuid4())
    output = BytesIO()
    with Image.new('RGB', (37, 43), (121, 34, 67)) as image:
        image.save(output, 'JPEG')
    blob = output.getvalue()
    policy = matching_policy(config)
    with seed_connection(config.database, version) as db:
        from stash_ai.recognition.cold_payloads import put
        stored_crop = put(db, blob) if version is not None else blob
        db.execute('INSERT INTO people VALUES (?,?,?,?,?,?)', (person, scope, namespace(config), 1., '900', 'private-token'))
        scans = {}
        for scene in ('2', '10'):
            scan = scans[scene] = str(uuid.uuid4())
            db.execute('INSERT INTO scans VALUES (?,?,?,?,?,?,?,?,?,?,?)',
                       (scan, scope, scene, namespace(config), 'input', scan_identity(config, namespace(config)), '{}', '{}', count, count, 'complete'))
        for index in range(count):
            scene, cue = ('2' if index < (count + 1) // 2 else '10'), index // 2
            observation = str(uuid.uuid4())
            quality = {'pixels': 32, 'sharpness': 5, 'pose_deviation': .1 if index % 2 == 0 else .3,
                       'crop_encoding': {'pixels': [37, 43], 'downscaled': True},
                       'crop_bounds': [0, 0, 37, 43]}
            db.execute('INSERT INTO observations VALUES (?,?,?,?,?,?,?,?,?,?,?,?)',
                       (observation, scans[scene], cue, float(cue) * 10, 'http://user:secret@stash/sprite?token=private',
                        '[0,0,160,160]', json.dumps(FACE.row), json.dumps(quality), None, 4, b'\x00\x00\x80\x3f' + bytes(12), stored_crop))
            db.execute('INSERT INTO members VALUES (?,?)', (observation, person))
            reason = 'known_identity' if index % 2 == 0 else 'auxiliary_identity'
            payload = {'observation': observation, 'reason': reason, 'scores': [.87, .61],
                       'policy': policy, 'representative_limit': 2,
                       'embedding': 'raw-embedding-must-not-export', 'image': 'raw-image-must-not-export'}
            db.execute('INSERT INTO candidates VALUES (?,?,?,?,?,?)',
                       (str(uuid.uuid4()), scans[scene], policy, person, 'accepted', json.dumps(payload)))
        db.commit()
    return config, person, blob


def test_all_faces_export_beyond_reference_and_128_limits_with_exact_pixels(tmp_path):
    config, person, blob = seed(tmp_path, count=137)
    before = config.database.read_bytes()
    target = tmp_path / 'identity'
    result = export(config, target, identity_id=person)
    assert result['summary'] == {'members': 137, 'pngs_exported': 137, 'missing_crops': 0,
                                 'invalid_crops': 0, 'roles': {'anchor': 69, 'auxiliary': 68, 'unknown': 0},
                                 'complete': True}
    assert len(list(target.glob('*.png'))) == 411  # Clean, annotated and threshold copies.
    assert sum(item['current_reference_selected'] for item in result['samples']) == 2
    assert result['cue_index_base'] == 0
    assert result['samples'][0]['scene_id'] == '2' and result['samples'][-1]['scene_id'] == '10'
    # Even samples below today's sharpness gate remain part of this identity.
    assert result['samples'][0]['quality']['sharpness'] < config.data['detection']['min_sharpness']
    names = []
    with Image.open(BytesIO(blob)) as original:
        for sample in result['samples']:
            name = sample['image']['file']
            names.append(name)
            assert f'scene-{sample["scene_id"]}_cue-{sample["cue_index"]:06d}_' in name
            assert sample['assignment']['role'] in name
            with Image.open(target / name) as png:
                assert png.format == 'PNG' and png.size == (37, 43)
                assert png.tobytes() == original.tobytes()
    assert len(set(names)) == 137
    text = (target / 'manifest.json').read_text()
    assert json.loads(text) == result
    for secret in ('private-token', 'raw-embedding-must-not-export', 'raw-image-must-not-export', 'user:secret', 'token=private'):
        assert secret not in text
    assert config.database.read_bytes() == before
    if os.name == 'posix':
        assert target.stat().st_mode & 0o777 == 0o700
        assert all(path.stat().st_mode & 0o777 == 0o600 for path in target.iterdir())


def test_recorded_context_view_merge_and_origins_explain_assignment(tmp_path):
    config, person, _ = seed(tmp_path)
    with FaceDatabase(config.database) as state:
        db = state.connection
        sample = db.execute('SELECT * FROM candidates LIMIT 1').fetchone()
        payload = json.loads(sample['payload'])
        predecessor = str(uuid.uuid4())
        db.execute('INSERT INTO people VALUES (?,?,?,?,?,?)',
                   (predecessor, 'scope', namespace(config), 0., '899', 'old-token'))
        db.execute('INSERT INTO identity_merges VALUES (?,?,?,?,?)',
                   (predecessor, person, 2., json.dumps({'support_seconds': [10, 20], 'scores': {'minimum_cross_similarity': .81}}), 'confirmed'))
        payload.update(reason='same_scene_identity', merged_from=predecessor,
                       same_scene_context={'threshold': .62, 'cohesion_threshold': .57,
                                           'support': [{'seconds': 10., 'observation': 'supporting-face'}]})
        db.execute('UPDATE candidates SET payload=? WHERE id=?', (json.dumps(payload), sample['id']))
        db.execute('INSERT INTO identity_origins VALUES (?,?,?)', ('key', predecessor, payload['observation']))
        # A separate historical decision is preserved without overriding current evidence.
        db.execute('INSERT INTO candidates VALUES (?,?,?,?,?,?)',
                   ('old-decision', sample['scan'], 'old-policy', predecessor, 'accepted',
                    json.dumps({'observation': payload['observation'], 'reason': 'view_identity',
                                'view_prototype': {'medoid': 'face', 'match_score': .91, 'threshold': .82}})))
        db.commit()
    result = export(config, tmp_path / 'identity', performer_id='899')
    assert result['requested_identity']['id'] == predecessor
    assert result['identity']['id'] == person
    assert result['identity_merges'][0]['evidence']['support_seconds'] == [10, 20]
    sample = next(row for row in result['samples'] if row['observation_id'] == payload['observation'])
    assert sample['assignment']['category'] == 'anchor-same-scene'
    assert sample['assignment']['evidence_status'] == 'recorded_current_policy'
    assert sample['original_identity_ids'] == [predecessor]
    current = next(item for item in sample['decisions'] if item['matches_current_policy'])
    assert current['recorded']['scores'] == [.87, .61]
    assert current['recorded']['same_scene_context']['threshold'] == .62
    old = next(item for item in sample['decisions'] if not item['matches_current_policy'])
    assert old['supports_membership'] and old['recorded']['view_prototype']['match_score'] == .91


def test_missing_truncated_and_invalid_crops_are_counted_and_cli_returns_incomplete(tmp_path):
    config, person, blob = seed(tmp_path)
    with sqlite3.connect(config.database) as db:
        ids = [row[0] for row in db.execute('SELECT id FROM observations ORDER BY rowid')]
        for observation, data in zip(ids, (None, b'not an image', blob[:100])):
            db.execute('UPDATE observations SET crop=? WHERE id=?', (data, observation))
    target = tmp_path / 'identity'
    assert main(['report-identity', '--performer-id', '900', '--face-config', str(tmp_path / 'faces.yml'),
                 '--faces-db', str(config.database), '--output-dir', str(target)]) == 1
    result = json.loads((target / 'manifest.json').read_text())
    assert result['summary']['members'] == 5 and result['summary']['pngs_exported'] == 2
    assert result['summary']['missing_crops'] == 1 and result['summary']['invalid_crops'] == 2
    assert not result['summary']['complete']
    assert sum(item['image']['file'] is None for item in result['samples']) == 3


def test_no_decision_and_old_policy_are_explicit_never_inferred_from_scores(tmp_path):
    config, person, _ = seed(tmp_path)
    with sqlite3.connect(config.database) as db:
        candidates = db.execute('SELECT id,payload FROM candidates ORDER BY rowid').fetchall()
        first = json.loads(candidates[0][1])['observation']
        second = json.loads(candidates[1][1])['observation']
        db.execute('DELETE FROM candidates WHERE id=?', (candidates[0][0],))
        db.execute("UPDATE candidates SET policy='old' WHERE id=?", (candidates[1][0],))
    result = export(config, tmp_path / 'identity', identity_id=person)
    missing = next(row for row in result['samples'] if row['observation_id'] == first)
    assert missing['assignment']['role'] == 'unknown'
    assert missing['assignment']['evidence_status'] == 'membership_only'
    assert not missing['decisions'] and '_unknown_' in missing['image']['file']
    historical = next(row for row in result['samples'] if row['observation_id'] == second)
    assert historical['assignment']['evidence_status'] == 'recorded_other_policy'
    assert historical['assignment']['role'] == 'auxiliary'


def test_unaccepted_or_other_person_decisions_do_not_explain_membership(tmp_path):
    config, person, _ = seed(tmp_path)
    with sqlite3.connect(config.database) as db:
        db.execute("UPDATE candidates SET status='withheld'")
        db.execute("UPDATE candidates SET status='accepted',person='someone-else' WHERE rowid=1")
    result = export(config, tmp_path / 'identity', identity_id=person)
    assert result['summary']['roles']['unknown'] == 5
    assert all(not decision['supports_membership'] for row in result['samples'] for decision in row['decisions'])


@pytest.mark.parametrize('reason,category', [
    ('candidate_group', 'anchor'), ('known_identity', 'anchor'),
    ('same_scene_identity', 'anchor-same-scene'), ('anchor_view_identity', 'anchor-view'),
    ('cross_scene_identity', 'anchor-cross-scene'), ('cross_scene_provisional', 'anchor-cross-scene'),
    ('auxiliary_identity', 'auxiliary'), ('view_identity', 'auxiliary-view'),
])
def test_recorded_assignment_category_is_not_relabelled_by_current_quality(tmp_path, reason, category):
    config, person, _ = seed(tmp_path, count=1)
    with sqlite3.connect(config.database) as db:
        candidate, raw = db.execute('SELECT id,payload FROM candidates').fetchone()
        payload = json.loads(raw)
        payload['reason'] = reason
        db.execute('UPDATE candidates SET payload=? WHERE id=?', (json.dumps(payload), candidate))
        # Current quality marks this sample as an anchor even if the original
        # accepted path was auxiliary; the two concepts must remain distinct.
        db.execute("UPDATE observations SET quality=json_set(quality,'$.pose_deviation',0.1)")
    result = export(config, tmp_path / 'identity', identity_id=person)
    sample = result['samples'][0]
    assert sample['assignment']['category'] == category
    assert f'_{category}_' in sample['image']['file']
    assert sample['current_anchor_eligible']
    assert sample['decisions'][0]['explanation']


def test_selection_disambiguates_scope_and_filters_namespace_before_creating_output(tmp_path):
    config, person, _ = seed(tmp_path)
    with sqlite3.connect(config.database) as db:
        db.execute('INSERT INTO people VALUES (?,?,?,?,?,?)',
                   ('other-scope', 'second-scope', namespace(config), 1., '900', 'other-token'))
        db.execute('INSERT INTO people VALUES (?,?,?,?,?,?)',
                   ('other-model', 'scope', 'other-namespace', 1., '900', 'other-model-token'))
    with pytest.raises(ValueError, match='ambiguous'):
        export(config, tmp_path / 'ambiguous', performer_id='900')
    assert not (tmp_path / 'ambiguous').exists()
    result = export(config, tmp_path / 'selected', performer_id='900', scope='scope')
    assert result['identity']['id'] == person
    with pytest.raises(ValueError, match='No identity'):
        export(config, tmp_path / 'wrong-model', identity_id='other-model')
    with pytest.raises(ValueError, match='No identity'):
        export(config, tmp_path / 'wrong-scope', identity_id=person, scope='second-scope')


def test_cli_offline_dispatch_never_enters_run_stash_or_inference(tmp_path, monkeypatch):
    config, person, _ = seed(tmp_path)
    from stash_ai.recognition import run, models
    def forbidden(*args, **kwargs):
        pytest.fail('Identity report must be offline and read-only')
    monkeypatch.setattr(run, 'execute', forbidden)
    monkeypatch.setattr(run, 'Services', forbidden)
    monkeypatch.setattr(models, 'ensure_assets', forbidden)
    with FaceDatabase(config.database) as live_writer:
        live_writer.start_run('scope', ['2'], {})
        assert main(['report-identity', '--identity-id', person, '--face-config', str(tmp_path / 'faces.yml'),
                     '--faces-db', str(config.database), '--output-dir', str(tmp_path / 'offline')]) == 0
        assert live_writer.connection.execute('SELECT status FROM runs').fetchone()[0] == 'running'


def test_export_consumes_real_scanning_and_cold_rebuild_records(tmp_path, monkeypatch):
    from tests.test_recognition_run import setup, run
    config, stash, services, _ = setup(tmp_path, monkeypatch)
    assert run(config, services, '1', '2') == 0
    before = config.database.read_bytes()
    result = export(config, tmp_path / 'identity', performer_id=stash.links['2'][-1])
    assert result['summary']['members'] == result['summary']['pngs_exported'] == 6
    assert {sample['scene_id'] for sample in result['samples']} == {'1', '2'}
    assert all(sample['detection_policy_matches_current'] for sample in result['samples'])
    assert all(sample['assignment']['evidence_status'] == 'recorded_current_policy' for sample in result['samples'])
    assert all(decision['recorded']['identity_basis'] == 'cold_selected_replay'
               for sample in result['samples'] for decision in sample['decisions'])
    assert config.database.read_bytes() == before


def test_current_references_match_the_recognition_bank(tmp_path):
    import struct
    from stash_ai.recognition.clustering import _groups

    config, person, _ = seed(tmp_path, count=4)
    with FaceDatabase(config.database) as state:
        db = state.connection
        ids = [r[0] for r in db.execute(
            'SELECT o.id FROM observations o JOIN scans s ON s.id=o.scan ORDER BY CAST(s.scene AS INTEGER),o.id')]
        for i, oid in enumerate(ids):
            reason = 'final_recovery_identity' if i == 0 else 'known_identity'
            vector = (0., 1., 0., 0.) if i == 3 else (1., 0., 0., 0.)
            db.execute("UPDATE observations SET cue=?,seconds=?,embedding=?,quality=json_set(quality,"
                       "'$.pose_deviation',.1,'$.sharpness',?,'$.pixels',?) WHERE id=?",
                       (i, i*10, struct.pack('<4f', *vector), 20 + i*20, 100*(i+1), oid))
            db.execute("UPDATE candidates SET payload=json_set(payload,'$.reason',?) "
                       "WHERE json_extract(payload,'$.observation')=?", (reason, oid))
        db.commit()
        group, = _groups(db, 'scope', namespace(config), config.data['clustering'])
        assert set(group.sample_ids) == set(ids[2:])

    samples = export(config, tmp_path/'audit', identity_id=person)['samples']
    assert samples[0]['assignment']['category'] == 'anchor-recovered'
    assert samples[0]['current_anchor_eligible']
    assert [row['current_reference_eligible'] for row in samples] == [False, True, True, True]
    assert {row['observation_id'] for row in samples if row['current_reference_selected']} == set(group.sample_ids)


def test_reference_eligibility_cost_is_bounded_by_reported_members(tmp_path):
    from stash_ai.recognition.clustering import strict_reference_admission
    from stash_ai.recognition.reference_compatibility import fallback_sql

    config, person, _ = seed(tmp_path, count=1)
    ns = namespace(config)
    with FaceDatabase(config.database) as state:
        db = state.connection
        eligible = strict_reference_admission(config.data['clustering'], scan_policy=scan_identity(config, ns),
                                              compatibility=fallback_sql(db, config, ns))

        def query_cost():
            ticks = []
            db.set_progress_handler(lambda: ticks.append(1), 100)
            try:
                assert db.execute('SELECT '+eligible+' FROM observations o JOIN members m ON m.observation=o.id '
                                  'WHERE m.person=?', (person,)).fetchone()[0] == 1
            finally:
                db.set_progress_handler(None, 0)
            return len(ticks)

        initial = query_cost()
        template = list(db.execute('SELECT * FROM scans LIMIT 1').fetchone())
        other_scans = [(f'scan-{i}', template[1], str(100+i), *template[3:]) for i in range(200)]
        db.executemany('INSERT INTO scans VALUES (?,?,?,?,?,?,?,?,?,?,?)', other_scans)
        assert query_cost() <= initial + 2


def test_invalid_reference_vector_keeps_identity_export_available(tmp_path):
    config, person, _ = seed(tmp_path, count=1)
    with sqlite3.connect(config.database) as db:
        db.execute('UPDATE observations SET embedding=zeroblob(16)')
    result = export(config, tmp_path/'audit', identity_id=person)
    assert result['samples'][0]['current_reference_selected'] is None
    assert 'embedding' in result['current_reference_selection_error']


def test_output_refuses_existing_directory_and_write_failure_is_fatal(tmp_path, monkeypatch):
    config, person, _ = seed(tmp_path)
    target = tmp_path / 'existing'
    target.mkdir()
    (target / 'keep.txt').write_text('preserve')
    with pytest.raises(FileExistsError):
        export(config, target, identity_id=person)
    assert (target / 'keep.txt').read_text() == 'preserve'
    from stash_ai.recognition import identity_report
    def fail(*args):
        raise OSError('synthetic disk full')
    monkeypatch.setattr(identity_report, '_png', fail)
    with pytest.raises(OSError, match='disk full'):
        export(config, tmp_path / 'failure', identity_id=person)
    assert not (tmp_path / 'failure').exists()
    monkeypatch.undo()
    retried = export(config, tmp_path / 'failure', identity_id=person, stream=True)
    manifest = json.loads((tmp_path / 'failure' / 'manifest.json').read_text())
    assert len(manifest['samples']) == retried['summary']['members']


def test_missing_database_or_invalid_selection_never_creates_outputs(tmp_path):
    config = load(root=tmp_path)
    with pytest.raises(ValueError, match='does not exist'):
        export(config, tmp_path / 'missing', identity_id='x')
    assert not config.database.exists() and not (tmp_path / 'missing').exists()
    for args in (['report-identity'], ['report-identity', '--output-dir', 'out'],
                 ['report-identity', '--identity-id', 'x', '--performer-id', '1', '--output-dir', 'out']):
        with pytest.raises(SystemExit):
            parser().parse_args(args)


@pytest.mark.parametrize('change', ['cycle', 'scope', 'membership'])
def test_incompatible_merge_history_and_members_fail_before_writing(tmp_path, change):
    config, person, _ = seed(tmp_path)
    with sqlite3.connect(config.database) as db:
        if change == 'membership':
            db.execute("UPDATE scans SET scope='other-scope'")
        else:
            db.execute('INSERT INTO people VALUES (?,?,?,?,?,?)',
                       ('other', 'other-scope' if change == 'scope' else 'scope', namespace(config), 0., None, 'other'))
            db.execute('INSERT INTO identity_merges VALUES (?,?,?,?,?)', (person, 'other', 1., '{}', 'confirmed'))
            if change == 'cycle':
                db.execute('INSERT INTO identity_merges VALUES (?,?,?,?,?)', ('other', person, 1., '{}', 'confirmed'))
    with pytest.raises(ValueError, match='cycle|scope|incompatible'):
        export(config, tmp_path / 'invalid', identity_id=person)
    assert not (tmp_path / 'invalid').exists()


@pytest.mark.parametrize('version', [13, 14])
def test_historical_export_preserves_face_and_body_members_and_pixels(tmp_path, version):
    config, person, jpeg = seed(tmp_path, count=3, version=version)
    from stash_ai.recognition.cold_payloads import put
    expected_body_pixels = {}
    with closing(sqlite3.connect(config.database)) as db:
        faces = dict(db.execute('SELECT id,crop FROM observations ORDER BY rowid'))
        assert all(crop.startswith(b'crop:') == (version == 14) for crop in faces.values())
        for cue, face in enumerate(faces):
            body_id = 'body-' + face
            with Image.new('RGB', (40, 60), (20, 40, cue)) as body:
                expected_body_pixels[body_id] = body.tobytes()
                buffer = BytesIO()
                body.save(buffer, 'BMP')
            crop = put(db, buffer.getvalue())
            scan, = db.execute('SELECT scan FROM observations WHERE id=?', (face,)).fetchone()
            db.execute("INSERT INTO body_observations VALUES (?,?,?,?,?,NULL,'{}','{}',NULL,?,?)",
                       (body_id, scan, cue, float(cue), 'old-contract', bytes(16384), crop))
            db.execute("INSERT INTO body_members VALUES (?,?,'anchor','accepted','old-policy','{}')",
                       (body_id, person))
        db.commit()
    before = config.database.read_bytes()
    target = tmp_path / 'identity'
    assert main(['report-identity', '--identity-id', person, '--face-config', str(tmp_path / 'faces.yml'),
                 '--faces-db', str(config.database), '--output-dir', str(target)]) == 0
    report = json.loads((target / 'manifest.json').read_text())
    samples = {row['observation_id']: row for row in report['samples']}
    assert samples.keys() == faces.keys() | expected_body_pixels.keys()
    assert [samples[face]['assignment']['role'] for face in faces] == ['anchor', 'auxiliary', 'anchor']
    with Image.open(BytesIO(jpeg)) as original:
        for face in faces:
            with Image.open(target / samples[face]['image']['file']) as image:
                assert image.mode == 'RGB' and image.size == original.size and image.tobytes() == original.tobytes()
    for body_id, pixels in expected_body_pixels.items():
        row = samples[body_id]
        assert row['evidence_kind'] == 'person' and row['linked_face'] is None
        assert row['assignment'] == {'role': 'anchor', 'status': 'accepted'}
        assert not row['contract_matches_current'] and not row['policy_matches_current'] and not row['current_anchor_eligible']
        with Image.open(target / row['image']['file']) as image:
            assert image.mode == 'RGB' and image.size == (40, 60) and image.tobytes() == pixels
    assert config.database.read_bytes() == before

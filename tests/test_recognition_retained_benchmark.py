"""Real-evidence benchmark input stays read-only and emits bounded hashes/counts."""
import hashlib
import json
from dataclasses import replace
import sqlite3

import pytest

from benchmarks import benchmark_recognition_retained as benchmark
from stash_ai.recognition.config import plain
from stash_ai.recognition.database import FaceDatabase
from tests.test_recognition_clustering import setup
from benchmarks.benchmark_recognition_replay import fixture


def test_retained_benchmark_never_opens_a_writer_or_reads_images(tmp_path, monkeypatch):
    config = setup(tmp_path)
    with FaceDatabase(config.database) as state:
        fixture(state, 4, 16, 4)
        state.connection.execute("UPDATE observations SET source='https://private.invalid/secret-token', quality=?,crop=?",
                                 ('{"private":"quality"}', b'private JPEG payload'))
        state.connection.commit()
    before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in tmp_path.iterdir() if p.is_file()}
    original = benchmark._open_readonly
    def readonly(path):
        db = original(path)
        db.set_authorizer(lambda action, table, column, *_: sqlite3.SQLITE_DENY
            if action == sqlite3.SQLITE_READ and (table == 'observations' and column == 'crop'
                                                 or table == 'portraits' and column == 'image') else sqlite3.SQLITE_OK)
        return db
    monkeypatch.setattr(benchmark, '_open_readonly', readonly)
    monkeypatch.setattr(FaceDatabase, '__init__', lambda *_: pytest.fail('writer constructor used'))
    data = plain(config.data)
    data['execution']['rebuild_checkpoint_scenes'] = 1  # Benchmark must override disk checkpoints.
    result = benchmark.run(replace(config, data=data), all_scenes=True, namespace='ns', workers=(1, 2))
    assert result['identical_semantics'] and result['source_read_only']
    assert result['manifest']['scenes'] == 4
    assert {t['mode'] for t in result['trials']} == {'cold', 'cached'}
    assert all(t['memory']['method'] == 'sampled-process-rss' for t in result['trials'])
    assert all(t['profile']['cpu']['submitted_blocks'] == 0 for t in result['trials'] if t['mode'] == 'cached')
    text = json.dumps(result)
    assert not any(v in text for v in ('private.invalid', 'secret-token', 'private JPEG', 'private"'))
    after = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in tmp_path.iterdir() if p.is_file()}
    assert before == after
    assert not list(tmp_path.glob('*replay*'))


def test_latest_partial_scan_cannot_fall_back_to_older_complete_evidence(tmp_path):
    config = setup(tmp_path)
    with FaceDatabase(config.database) as state:
        fixture(state, 4, 16, 4)
        state.connection.execute("INSERT INTO scans SELECT 'newer',scope,scene,namespace,'new-input',policy_sha,"
                                 "manifest,coverage,total,0,'partial' FROM scans WHERE scene='1'")
        state.connection.commit()
    with pytest.raises(ValueError, match='latest complete'):
        benchmark.run(config, ['1'], namespace='ns', workers=(1,))
    result = benchmark.run(config, all_scenes=True, namespace='ns', workers=(1,))
    assert result['manifest']['scenes'] == 3
    assert result['manifest']['skipped_latest_incomplete'] == 1


def test_reactivated_head_is_replayed_and_fingerprinted(tmp_path):
    from stash_ai.recognition.config import digest
    from stash_ai.recognition.scan_heads import activate

    cfg = setup(tmp_path)
    with FaceDatabase(cfg.database) as state:
        original = fixture(state, 1, 16, 1)
        db = state.connection
        db.execute("INSERT INTO scans SELECT 'newer',scope,scene,namespace,'new-input',policy_sha,"
                   "manifest,coverage,total,total,'complete' FROM scans")
        db.commit()
    newest = benchmark.run(cfg, ['1'], namespace='ns', workers=(1,))['manifest']
    assert newest['selected_observations'] == 0
    with FaceDatabase(cfg.database) as state:
        db = state.connection
        activate(db, db.execute('SELECT * FROM scans WHERE id=?', (original[0]['scan'],)).fetchone())
        db.commit()

    before = cfg.database.read_bytes()
    explicit = benchmark.run(cfg, ['1'], namespace='ns', workers=(1,))
    full = benchmark.run(cfg, all_scenes=True, namespace='ns', workers=(1,))
    assert explicit['manifest'] == full['manifest']
    manifest = explicit['manifest']
    assert manifest['selected_observations'] == 3
    assert manifest['selection_sha256'] == digest(original)
    assert manifest['retained_sha256'] != newest['retained_sha256']
    assert explicit['identical_semantics'] and full['identical_semantics']
    assert cfg.database.read_bytes() == before


def test_foreign_or_executable_schema_is_refused_without_modification(tmp_path):
    config = setup(tmp_path)
    with FaceDatabase(config.database) as state:
        fixture(state, 4, 16, 4)
        state.connection.execute('CREATE VIEW foreign_view AS SELECT * FROM scans')
        state.connection.commit()
    before = config.database.read_bytes()
    with pytest.raises(ValueError, match='triggers or views'):
        benchmark.run(config, all_scenes=True, namespace='ns', workers=(1,))
    assert config.database.read_bytes() == before


def test_labelled_replay_measures_physical_quality_and_sqlite_reads(tmp_path):
    from tests.test_recognition_body_identity import configuration, scene
    cfg=configuration(tmp_path)
    with FaceDatabase(cfg.database) as state:
        item,ids=scene(state.connection,cfg)
        state.connection.commit()
    manifest=tmp_path/'labels.json'
    manifest.write_text(json.dumps(dict(scenes=['1'],observations={i:dict(truth='A',slices=['back']) for i in ids})))
    result=benchmark.run(cfg,namespace='ns',workers=(1,),validation=manifest)
    assert result['identical_semantics']
    for trial in result['trials']:
        assert trial['quality']['fragments_per_performer']=={'A':1}
        assert trial['quality']['physical_coverage']==1
        assert trial['sqlite_select_statements']>0 and trial['sqlite_rows_fetched']>0


def test_mixed_labels_measure_visible_coverage_and_distinguish_joins_from_splits(tmp_path):
    from tests.test_recognition_body_identity import configuration, scene

    cfg = configuration(tmp_path)
    with FaceDatabase(cfg.database) as state:
        db = state.connection
        _, ids = scene(db, cfg)
        scene(db, cfg, '2', vectors=[[0, 1]] * 3)
        geometry = dict(bounds=[0, 0, 100, 100], keypoints=[[50, 50]] * 17)
        db.execute('UPDATE body_observations SET geometry=?', (json.dumps(geometry),))
        db.commit()

    def point(truth):
        return dict(truth=truth, point=[50, 50])

    manifest = tmp_path / 'mixed.json'
    labels = dict(scenes=['1', '2'], observations={ids[0]: dict(truth='A', slices=[])},
                  visible_people={'1': {'0': [point('A')], '1': [point('B')]},
                                  '2': {'0': [point('A'), dict(truth='C', binding='unbound')]}})
    manifest.write_text(json.dumps(labels))
    before = cfg.database.read_bytes()
    result = benchmark.run(cfg, namespace='ns', workers=(1,), validation=manifest)
    assert cfg.database.read_bytes() == before
    assert [trial['mode'] for trial in result['trials']] == ['cold', 'cached']
    for trial in result['trials']:
        quality = trial['quality']
        assert quality['physical_coverage'] == .75
        assert quality['physical_false_joins'] == 1
        assert quality['physical_false_splits'] == 1
        assert quality['fragments_per_performer'] == {'A': 2, 'B': 1, 'C': 0}

    labels['visible_people']['1']['3'] = [dict(truth='outside', binding='unbound')]
    manifest.write_text(json.dumps(labels))
    with pytest.raises(ValueError, match='Label outside VTT range'):
        benchmark.run(cfg, namespace='ns', workers=(1,), validation=manifest)


def test_prefetch_uses_identical_frozen_inputs_and_semantics(tmp_path, monkeypatch):
    from tests.test_recognition_body_identity import configuration, scene
    from stash_ai.recognition.body_reads import scene_prefetch
    monkeypatch.setattr('stash_ai.recognition.compute.available_cpus',lambda:4)
    cfg = configuration(tmp_path)
    cfg.data['execution']['rebuild_cohort_backend'] = 'threads'
    with FaceDatabase(cfg.database) as state:
        for i in range(1,5):
            scene(state.connection, cfg, str(i))
        state.connection.commit()
    result = benchmark.run(cfg, namespace='ns', all_scenes=True, workers=(2,), compare_prefetch=True)
    assert result['identical_semantics'] and len(result['trials']) == 4 and not scene_prefetch.get()
    assert any(r['prefetch'] and sum(r['prefetched_scenes']) > 0 for r in result['summary'])

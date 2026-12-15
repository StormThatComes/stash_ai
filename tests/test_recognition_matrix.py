import json
from pathlib import Path
from zipfile import ZipFile

import pytest
import yaml

from benchmarks.recognition_ab import generate
from benchmarks.recognition_matrix import MATRIX, common_policy, matrix_report, stability
from stash_ai.recognition.config import digest, load


def seed(tmp_path):
    base = Path(__file__).resolve().parents[1]
    source = yaml.safe_load((base/'facial_recognition.yml').read_text(encoding='utf-8'))
    if 'execution_file' in source:
        profile = base/source.pop('execution_file')
        source['execution'] = yaml.safe_load(profile.read_text(encoding='utf-8'))['execution']
    source['pose']['estimator']['backend'] = 'pmpose'
    source['pose']['mask'].update(enabled=True, rf_mask_first=True, backend='rfdetr_seg_large')
    path = tmp_path/'seed.yml'
    path.write_text(yaml.safe_dump(source), encoding='utf-8')
    return path


def test_matrix_controlled_dimensions_and_stale_sidecars(tmp_path):
    source = seed(tmp_path)
    stale = tmp_path/'recognition_ab_A.sqlite3.inference-cache.sqlite'
    stale.touch()
    with pytest.raises(FileExistsError):
        list(generate(source, matrix=True))
    stale.unlink()
    files = list(generate(source, matrix=True))
    assert [p.stem[-1] for p in files] == list('AEBCD')
    assert len({common_policy(p, p.stem[-1]) for p in files}) == 1
    assert len({load(p).database for p in files}) == 5
    cfg = yaml.safe_load(files[0].read_text())
    cfg['pose']['detector']['score_threshold'] = .51
    files[0].write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError, match='settings'):
        common_policy(files[0], 'A')


def trial(path, phase, *, merged=False, duplicate=False, reused=False):
    name = path.stem[-1]
    run = name + ('cold' if reused else phase)
    prefix = path.with_suffix('.'+phase)
    settings = {'sapiensid.pose.score_threshold': MATRIX[name][0]}
    retained = [dict(run=run, status='success', policy_matches_current=True,
                     recorded_source_sha256='revision', matched_scenes=['1'])]
    goals = dict(groups=[], splits=[], complete_cast=[], physical_pairs=[],
                 observation_exclusions=[], positive_observations=[], scene_exclusions=[])
    rows = [dict(scene='1', cue=i, kind='face', seconds=i, quality=dict(pixels=50),
                 member=run+str(0 if merged else i), id=run+str(i), decision=dict(status='accepted'))
            for i in range(2)]
    if duplicate:
        rows.append(dict(rows[0], id='extra'))
    with ZipFile(str(prefix)+'.zip','w') as archive:
        archive.writestr('runs.json', json.dumps(dict(current=settings, retained=retained)))
        archive.writestr('summary.json', json.dumps(dict(kind='recognition_fragmentation_review',
                         export_source_sha256='revision', excess_fragments=0, fragmented_groups=0)))
        archive.writestr('scenes.json', json.dumps([dict(scene='1', total=2, complete=True)]))
        archive.writestr('goals.json', json.dumps(goals))
        archive.writestr('observations.jsonl', ''.join(json.dumps(row)+'\n' for row in rows))
    diag = dict(config_sha256=digest(load(path).data), recognition_source_sha256='revision', review_run=run,
                counts=dict(pose_cues=2, face_cues=2, scenes_processed=1),
                rebuild_profile=dict(counts=dict(checkpoint_rejected_limits=1)))
    profile = dict(command='run', outcome='completed', exit_code=0, run_diagnostics=diag,
                   stages=dict(Command=dict(total_s=10 if phase=='cold' else 3, peak=dict(rss_bytes=200))),
                   inference_profile=dict(counts=dict(inference_cache_miss_checksum=2)))
    Path(str(prefix)+'.json').write_text(json.dumps(profile))


def test_matrix_preserves_global_id_renaming_and_rejects_split_merge_and_reuse(tmp_path):
    paths = list(generate(seed(tmp_path), matrix=True))
    for path in paths:
        for phase in ('cold', 'warm'):
            trial(path, phase)
    report = matrix_report(tmp_path)
    assert report['batch_parity']
    assert set(report['warm']['differences']) == {'AE','AB','AC','BD','CD'}
    assert report['cold']['runs']['A']['seconds'] == 10
    assert report['warm']['runs']['E']['seconds'] == 3
    assert report['warm']['runs']['E']['cache_counters'] == dict(
        inference_cache_miss_checksum=2, checkpoint_rejected_limits=1)
    trial(paths[1], 'warm', merged=True)
    failed = matrix_report(tmp_path, batch_only=True)
    assert not failed['batch_parity']
    assert failed['warm']['differences']['AE']['stability']['joined_ids'] == 1
    trial(paths[1], 'warm', duplicate=True)
    assert not matrix_report(tmp_path, batch_only=True)['batch_parity']
    trial(paths[1], 'warm', reused=True)
    with pytest.raises(ValueError, match='reused'):
        matrix_report(tmp_path, batch_only=True)


def test_lost_unassigned_changed_or_unscored_locations_block_parity():
    original = ({1: ('a', 'ok'), 2: ('a', 'ok')}, 0)
    for candidate in (({},0), (original[0],1), ({1:('a','ok'), 2:(None,'ok')},0),
                      ({1:('a','ok'), 2:('a','new')},0), ({1:('a','ok'), 2:('b','ok')},0)):
        assert not stability(original, candidate)['identical']
    assert not stability(({},0), ({},0))['identical']

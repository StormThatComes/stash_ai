"""Compare one Sapiens recognition change at a time on identical, isolated VTT scans."""
import argparse
from contextlib import closing, contextmanager, redirect_stdout
from dataclasses import replace
import json
from pathlib import Path
import sqlite3
import sys
import tempfile

from benchmarks.benchmark_crowded_vtt import CheckedSource, compare_pose, pose_records, score
from stash_ai.recognition import command_profile
from stash_ai.recognition.cli import parser as recognition_parser
from stash_ai.recognition.config import load, plain, validate
from stash_ai.recognition.crowd_labels import validate as validate_labels
from stash_ai.recognition.run import Services, execute
from stash_ai.recognition.work_locations import work_root


def variants(config, directory, *, cuda_variants=False):
    base = plain(config.data)
    if base['sapiensid']['pose']['backend'] != 'sapiens' or not base['sapiensid']['collection']['enabled']:
        raise ValueError('Select Sapiens Pose and enable body collection in the input policy.')
    pose = base['sapiensid']['pose']
    pose.update(sapiens_variant='0.6b', sapiens_batch_size=4)
    base['models']['alignment_filter'] = 'spline36'
    base['execution'].update(scan_cpu_workers=8, sapiens_precision='fp32', sapiens_device_decode=False, sapiens_coco17_head=False,
                             profile_rebuild=True, profile_cuda_every=1)
    changes = [('baseline', (), {}), ('0.3b', ('sapiensid', 'pose'), {'sapiens_variant': '0.3b'}),
               ('batch-6', ('sapiensid', 'pose'), {'sapiens_batch_size': 6}),
               ('lanczos4', ('models',), {'alignment_filter': 'lanczos4'}),
               ('workers-12', ('execution',), {'scan_cpu_workers': 12})]
    changes.append(('coco17-head', ('execution',), {'sapiens_coco17_head': True}))
    if cuda_variants:
        import torch
        if base['models']['device'] == 'cpu' or not torch.cuda.is_available():
            raise ValueError('--cuda-variants requires CUDA.')
        changes.append(('fp16', ('execution',), {'sapiens_precision': 'fp16'}))
        if torch.cuda.is_bf16_supported():
            changes.append(('bf16', ('execution',), {'sapiens_precision': 'bf16'}))
        changes.append(('cuda-decode', ('execution',), {'sapiens_device_decode': True}))
    for name, path, values in changes:
        data = plain(base)
        target = data
        for key in path:
            target = target[key]
        target.update(values)
        data['execution']['rebuild_scratch_directory'] = str(directory / name / 'work')
        validate(data)
        yield name, replace(config, data=data, database=directory / name / 'faces.sqlite3')


def run(config, scenes, labels, directory, *, cuda_variants=False, services=None):
    services = services or Services()
    catalogue = {}
    results = {}
    reference = None
    for name, cfg in variants(config, directory, cuda_variants=cuda_variants):
        @contextmanager
        def checked_source(client, scene, settings):
            with services.source(client, scene, settings) as source:
                yield CheckedSource(source, str(scene['id']), catalogue, name == 'baseline')

        isolated = replace(services, source=checked_source, publish_results=False, metadata=None, metadata_config=None)
        cfg.database.parent.mkdir(parents=True, exist_ok=False)
        profile = cfg.database.with_name('profile.json')
        options = ['run', '--profile-json', str(profile), '--progress-style', 'off']
        for scene in scenes:
            options.extend(('--scene-id', scene))
        args = recognition_parser().parse_args(options)
        with redirect_stdout(sys.stderr):
            status = command_profile.execute(args, cfg, lambda: execute(args, cfg, services=isolated))
        if status:
            raise RuntimeError(f'Sapiens comparison {name} failed with status {status}.')
        report = json.loads(profile.read_text(encoding='utf-8'))
        with closing(sqlite3.connect(cfg.database)) as db:
            db.row_factory = sqlite3.Row
            selected = []
            for scene, scan, total in db.execute('SELECT scene,id,total FROM scans'):
                if sum(key[0] == scene for key in catalogue) != total:
                    raise ValueError(f'Incomplete VTT coverage for scene {scene}.')
                if any(int(cue) >= total for cue in labels.get(scene, {})):
                    raise ValueError(f'Label outside VTT range for scene {scene}.')
                selected.append(dict(scene=scene, scan=scan))
            if {row['scene'] for row in selected} != set(scenes):
                raise ValueError(f'Incomplete selection in {name}.')
            records = pose_records(db, selected)
            vtt = report['stages']['Recognition VTT']
            result = dict(command_seconds=report['stages']['Command']['total_s'],
                          vtt_seconds=vtt['total_s'], vtt_peak=vtt.get('peak', {}),
                          profile=report.get('inference_profile', {}),
                          stages={key: row for key, row in report['stages'].items()
                                  if key.removeprefix('thread/').startswith(('sapiens_pose_', 'pose_model_acquire', 'pixel_result_wait'))},
                          accepted_identities=db.execute(
                              "SELECT count(*) FROM (SELECT person FROM members UNION SELECT person FROM body_members "
                              "WHERE status='accepted')").fetchone()[0],
                          unconfirmed_contact_face=db.execute(
                              "SELECT count(*) FROM body_members WHERE status='withheld' "
                              "AND json_extract(proof,'$.reason')='unconfirmed_contact_face'").fetchone()[0])
            if labels:
                result['labelled_quality'] = score(db, selected, labels, reference_config=cfg, fragmentation=True)
            if reference is None:
                reference = records
            else:
                result['change_from_baseline'] = compare_pose(reference, records, named_joints={
                    0: 'nose', 1: 'left_eye', 2: 'right_eye', 5: 'left_shoulder', 6: 'right_shoulder'})
            results[name] = result
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--scene-id', action='append', default=[])
    parser.add_argument('--labels', type=Path, help='Optional crowded VTT truth labels keyed by scene and cue.')
    parser.add_argument('--cuda-variants', action='store_true')
    args = parser.parse_args()
    config = load(args.config)
    labels = json.loads(args.labels.read_text(encoding='utf-8')) if args.labels else {}
    scenes = args.scene_id or list(labels)
    if not scenes:
        parser.error('Select scenes with --scene-id or --labels.')
    validate_labels(labels, scenes)
    with tempfile.TemporaryDirectory(prefix='sapiens-benchmark-', dir=work_root(config)) as directory:
        results = run(config, scenes, labels, Path(directory), cuda_variants=args.cuda_variants)
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()

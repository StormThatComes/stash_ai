"""Generate controlled PMPose variants and compare local command profiles and ZIPs."""
import argparse
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
from zipfile import ZipFile

import yaml
from benchmarks.recognition_matrix import MATRIX, common_policy, matrix_report
from benchmarks.fixed_controls import cache_profile, evaluate, freeze
from benchmarks.compare_fragmentation import compare, inventory
from stash_ai.recognition.config import digest, load


VARIANTS = ('baseline', 'targeted', 'fp16', 'two_scenes')


def generate(path, *, matrix=False):
    path = Path(path)
    load(path)
    source = yaml.safe_load(path.read_text(encoding='utf-8-sig'))
    if source.get('version') != 2 or source.get('pose',{}).get('estimator',{}).get('backend') != 'pmpose':
        raise ValueError('Expected an explicit PMPose v2 policy.')
    if 'execution_file' in source:
        profile = path.parent / source.pop('execution_file')
        source['execution'] = yaml.safe_load(profile.read_text(encoding='utf-8-sig'))['execution']
    if matrix:
        pose = source['pose']
        pose.setdefault('detector', {})['backend'] = 'rfdetr_xl'
        pose['estimator'].setdefault('pmpose', {})['variant'] = 'h'
    for name in (MATRIX if matrix else VARIANTS):
        policy = deepcopy(source)
        policy['pose'].setdefault('mask',{})['rf_rotation'] = 'targeted' if name=='targeted' else 'adaptive'
        gpu = policy.setdefault('execution',{}).setdefault('gpu',{})
        gpu.update(model_policy='sequential', pmpose_fused_flip=True, profile_every_n_batches=20,
                   pmpose_precision='fp16' if name=='fp16' else 'fp32',
                   sequential_scene_batch_size=2 if name=='two_scenes' else 1)
        if matrix:
            threshold, rotation, batch = MATRIX[name]
            policy['pose']['detector']['score_threshold'] = threshold
            policy['pose']['mask']['rf_rotation'] = rotation
            gpu['sequential_scene_batch_size'] = batch
        policy['execution'].setdefault('rebuild',{})['profile'] = True
        stem = 'recognition_ab_' + name
        policy.setdefault('storage',{}).update(database=stem+'.sqlite3',output_directory=stem)
        out = path.with_name(stem+'.yml')
        if out.with_suffix('').exists() or any(out.parent.glob(stem+'.sqlite3*')):
            raise FileExistsError(stem)
        with out.open('x',encoding='utf-8') as stream:
            yaml.safe_dump(policy,stream,sort_keys=False)
        cfg = load(out)
        mask = cfg.data['sapiensid']['pose']['refinement']
        if not (mask['enabled'] and mask['rf_mask_first']):
            raise ValueError('Enable RF mask-first for this experiment.')
        if matrix:
            common_policy(out, name)
        yield out


def quality(path):
    counts, owners = Counter(), {}
    with ZipFile(path) as archive:
        goals = json.loads(archive.read('goals.json'))
        split_ids = {i for group in goals['splits'] for i in group['different_people']}
        with archive.open('observations.jsonl') as stream:
            for line in stream:
                row = json.loads(line)
                if row['id'] in split_ids:
                    owners[row['id']] = row.get('member')
                if row['kind']!='body' or not row.get('contract_matches_current',True):
                    continue
                q = row.get('quality') or {}
                counts['bodies'] += 1
                if isinstance(q.get('keypoints'),int):
                    counts['measured_poses'] += 1
                    counts['points'] += q['keypoints']
                counts['rejected'] += int(bool(row.get('rejection')))
                counts['kim_measured'] += int(q.get('kim',{}).get('status')=='measured')
        for group in goals['splits']:
            ids = [owners.get(i) for i in group['different_people']]
            if not all(ids):
                counts['unscored_split_controls'] += 1
            elif len(set(ids))<len(ids):
                counts['split_collisions'] += 1
    return dict(counts,mean_keypoints=counts['points']/counts['measured_poses'] if counts['measured_poses'] else None)


def measure(profile, archive, policy=None):
    raw = json.loads(Path(profile).read_text(encoding='utf-8'))
    diag = raw['run_diagnostics']
    if raw.get('command')!='run' or raw.get('exit_code')!=0 or raw.get('outcome')!='completed':
        raise ValueError('Incomplete recognition run.')
    if policy and digest(load(policy).data)!=diag['config_sha256']:
        raise ValueError('Profile does not match the trial configuration.')
    clock = raw['stages']['Command']
    peak = clock.get('peak',{})
    pipeline = raw.get('inference_profile',{})
    counts = pipeline.get('counts',{})
    if diag.get('recognition_source_sha256'):
        with ZipFile(archive) as z:
            source = json.loads(z.read('summary.json')).get('export_source_sha256')
            if source and source != diag['recognition_source_sha256']:
                raise ValueError('The export and the run use different recognition sources.')
    rebuild = (diag.get('rebuild_profile') or {}).get('counts', {})
    causes = {k:v for k,v in counts.items() if k.startswith('inference_cache_')}
    causes.update({k:v for k,v in rebuild.items() if k.startswith(('ram_', 'checkpoint_'))})
    return dict(review_run=diag.get('review_run'), inference_cache=cache_profile(counts), rebuild_modes=diag.get('rebuild_modes'),
                cache_counters=causes, host_peak_bytes=peak.get('rss_bytes'),
                load_seconds={k:v['total_s'] for k,v in raw['stages'].items() if k.endswith('_model_load')},
                seconds=clock['total_s'], device_peak_bytes=peak.get('nvml_device_used_bytes'),
                source=diag.get('recognition_source_sha256'), counts=diag['counts'],
                rotation_jobs=counts.get('refinement_retry_jobs_rf_rotation'),
                rotations_selected=counts.get('rf_rotation_selected_people'),
                cuda=pipeline.get('cuda'),host=pipeline.get('host_stages'),
                quality=quality(archive), report=inventory(archive))


def comparison(base, candidate):
    proof = compare(base['report'],candidate['report'])
    if not proof['same_label_locations']:
        raise ValueError('Mismatched or incomplete scene or label coverage.')
    if not base['source'] or base['source']!=candidate['source']:
        raise ValueError('Mismatched recognition source.')
    for field in ('pose_cues','face_cues','scenes_processed'):
        if base['counts'].get(field) is None or base['counts'][field]!=candidate['counts'].get(field):
            raise ValueError('Mismatched workload: '+field)
    before, after = base['device_peak_bytes'], candidate['device_peak_bytes']
    before_cache, after_cache = (v.get('inference_cache',{}) for v in (base,candidate))
    drift = sorted(k for k in before_cache.keys() | after_cache.keys()
                   if k not in before_cache or k not in after_cache or
                   abs(before_cache[k]['hit_fraction']-after_cache[k]['hit_fraction']) >= .10)
    return dict(cache_drift=drift, reported_cache_stages=len(before_cache.keys() & after_cache.keys()),
                seconds_delta=candidate['seconds']-base['seconds'],
                speedup=base['seconds']/candidate['seconds'] if candidate['seconds'] else None,
                device_peak_delta_bytes=None if before is None or after is None else after-before,
                fragmentation=proof['delta'],quality_before=base['quality'],quality_after=candidate['quality'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action',required=True)
    prepare = commands.add_parser('prepare')
    prepare.add_argument('policy',type=Path)
    prepare.add_argument('--matrix',action='store_true',help='Create A/E batching and A-D detector trials.')
    review = commands.add_parser('compare')
    review.add_argument('directory',type=Path)
    mode = review.add_mutually_exclusive_group()
    mode.add_argument('--matrix',action='store_true',help='Compare cold and warm profiles separately.')
    mode.add_argument('--batch-only',action='store_true',help='Check A/E before running B-D.')
    parser.add_argument('--controls',type=Path,help='Optional historical ZIP with frozen split labels.')
    args = parser.parse_args()
    if args.action=='prepare':
        for name in generate(args.policy, matrix=args.matrix):
            print(name)
    elif args.matrix or args.batch_only:
        report = matrix_report(args.directory, args.controls, batch_only=args.batch_only)
        print(json.dumps(report,indent=2))
        if not report['batch_parity']:
            parser.exit(1, 'A/E decisions are different or could not be verified.\n')
    else:
        results = {}
        frozen = freeze(args.controls or args.directory/'recognition_ab_baseline.zip')
        for name in VARIANTS:
            stem = args.directory/('recognition_ab_'+name)
            results[name] = measure(stem.with_suffix('.json'),stem.with_suffix('.zip'),stem.with_suffix('.yml'))
            results[name]['frozen_splits'] = evaluate(frozen,stem.with_suffix('.zip'))
        print(json.dumps(dict(runs=results, differences={k:comparison(results['baseline'],v)
                          for k,v in results.items() if k!='baseline'}),indent=2))


if __name__ == '__main__':
    main()

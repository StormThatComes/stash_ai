"""Paired cold and warm detector trials with an independent batching control."""
from collections import Counter, defaultdict
from importlib.util import find_spec
import json
from zipfile import ZipFile

from benchmarks.fixed_controls import evaluate, freeze, location, samples
from stash_ai.recognition.config import digest, load, plain


MATRIX = {
    'A': (.55, 'adaptive', 1),
    'E': (.55, 'adaptive', 2),
    'B': (.50, 'adaptive', 1),
    'C': (.55, 'targeted', 1),
    'D': (.50, 'targeted', 1),
}
EDGES = ('AE', 'AB', 'AC', 'BD', 'CD')


def common_policy(path, name):
    """Validate the varied fields, then fingerprint everything else."""
    policy = plain(load(path).data)
    pose, gpu = policy['sapiensid']['pose'], policy['execution']
    mask = pose['refinement']
    settings = pose.pop('score_threshold'), mask.pop('rf_rotation'), gpu.pop('sequential_scene_batch_size')
    if (settings != MATRIX[name] or pose['backend'] != 'pmpose' or pose['pmpose_variant'] != 'h'
            or pose['detector'] != 'rfdetr_xl' or not mask['enabled'] or not mask['rf_mask_first']
            or gpu['gpu_model_policy'] != 'sequential' or gpu['pmpose_precision'] != 'fp32'
            or not gpu['pmpose_fused_flip'] or not gpu['profile_rebuild']):
        raise ValueError(f'Unexpected matrix settings for {name}.')
    storage = policy['storage']
    if (storage.pop('database') != path.with_suffix('.sqlite3').name
            or storage.pop('output_directory') != path.stem):
        raise ValueError('Each trial requires isolated storage.')
    return digest(policy)


def decisions(archive):
    """Match only unique observations. Identity identifiers are local to a run."""
    places, rows, counts = {}, [], Counter()
    fields = ('status', 'role', 'reference_role', 'reference_selected', 'reason', 'route')
    with ZipFile(archive) as z:
        for row in samples(z):
            loc = location(row)
            counts[loc] += 1
            if row['id'] in places:
                raise ValueError('Duplicate observation id in review.')
            places[row['id']] = loc
            decision = row.get('decision') or {}
            signature = (row.get('rejection'), row.get('anchor_reason'), row.get('strict_authority'),
                         *(decision.get(k) for k in fields))
            rows.append((loc, row.get('face'), row.get('member'), signature))
    result, unknown = {}, 0
    for loc, linked, member, signature in rows:
        face = places.get(linked)
        if not loc or counts[loc] != 1 or (linked and (not face or counts[face] != 1)):
            unknown += 1
            continue
        result[loc] = member, (face, signature)
    return result, unknown


def stability(before, after):
    """Report changed assignments, fragmentation and joining on the shared subset."""
    (left, unknown_left), (right, unknown_right) = before, after
    shared = left.keys() & right.keys()
    gained = lost = changed = 0
    forward, reverse = defaultdict(set), defaultdict(set)
    for loc in shared:
        (x, a), (y, b) = left[loc], right[loc]
        changed += a != b
        gained += bool(y) and not x
        lost += bool(x) and not y
        if x and y:
            forward[x].add(y)
            reverse[y].add(x)
    differences = dict(removed=len(left)-len(shared), added=len(right)-len(shared),
                       unscored_before=unknown_left, unscored_after=unknown_right,
                       gained_assignments=gained, lost_assignments=lost, changed_decisions=changed,
                       split_ids=sum(len(v)>1 for v in forward.values()),
                       joined_ids=sum(len(v)>1 for v in reverse.values()))
    return dict(shared=len(shared), identical=bool(shared) and not any(differences.values()), **differences)


def matrix_report(directory, controls=None, *, batch_only=False):
    from benchmarks.recognition_ab import comparison, measure

    names = ('A', 'E') if batch_only else tuple(MATRIX)
    stems = {n: directory / ('recognition_ab_' + n) for n in names}
    if len({common_policy(p.with_suffix('.yml'), n) for n, p in stems.items()}) != 1:
        raise ValueError('Uncontrolled policy changes between trials.')
    reference = controls or stems['A'].with_suffix('.cold.zip')
    frozen = freeze(reference)
    builder = None
    if find_spec('benchmarks.builder_controls') is not None:
        from benchmarks.builder_controls import freeze_builder, evaluate_builder
        builder = freeze_builder(reference)
    seen = set()
    phases, cold, consistency = {}, {}, {}
    for phase in ('cold', 'warm'):
        runs, observed, differences = {}, {}, {}
        for name, stem in stems.items():
            archive = stem.with_suffix(f'.{phase}.zip')
            with ZipFile(archive) as z:
                history = json.loads(z.read('runs.json'))
                settings = history['current']
            if settings.get('sapiensid.pose.score_threshold') != MATRIX[name][0]:
                raise ValueError(f'Unexpected export threshold for {name}.')
            runs[name] = measure(stem.with_suffix(f'.{phase}.json'), archive, stem.with_suffix('.yml'))
            run = runs[name]['review_run']
            retained = history['retained']
            if (not run or run in seen or len(retained) != 1 or retained[0]['run'] != run
                    or retained[0]['status'] != 'success' or not retained[0]['policy_matches_current']
                    or retained[0]['recorded_source_sha256'] != runs[name]['source']
                    or len(retained[0]['matched_scenes']) != runs[name]['report']['scenes']
                    or runs[name]['counts']['scenes_processed'] != runs[name]['report']['scenes']):
                raise ValueError(f'Unmatched or reused run for {name} ({phase}).')
            seen.add(run)
            runs[name]['frozen_splits'] = evaluate(frozen, archive)
            if builder is not None:
                runs[name]['frozen_builder'] = evaluate_builder(builder, archive)
            observed[name] = decisions(archive)
            if phase == 'warm':
                # Validate the same work, but never mix cache phases in speed ratios.
                comparison(phases['cold']['runs'][name], runs[name])
                consistency[name] = stability(cold.pop(name), observed[name])
        for a, b in EDGES:
            if b in names:
                pair = differences[a+b] = comparison(runs[a], runs[b])
                pair['stability'] = stability(observed[a], observed[b])
        if phase == 'cold':
            cold = observed
        phases[phase] = dict(runs=runs, differences=differences)
    passed = all(p['differences']['AE']['stability']['identical'] for p in phases.values())
    passed = passed and all(consistency[k]['identical'] for k in ('A', 'E'))
    return dict(batch_parity=passed, cold_vs_warm=consistency, **phases)

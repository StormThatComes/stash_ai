"""Fit masked recognition floors on labelled VTT observations and score held-out scenes."""
import argparse
from collections import Counter, defaultdict
from contextlib import closing
import csv
import json
from pathlib import Path
import sqlite3

import numpy as np

from stash_ai.recognition.config import load
from stash_ai.recognition import kim_policy
from stash_ai.recognition.sharpness_gates import (allows_missing_sharpness, detail_evidence, directional_score,
                                                  estimated, failure, gate_quality, interior_width, legacy_score,
                                                  regional_score, requires_pixels, texture_score, valid)
from stash_ai.recognition.sharpness_policy import INPUT_SPACE
from stash_ai.recognition.sharpness_recovery import COMPONENTS, MODE

LABELS = {'sharp', 'sharp_profile', 'motion', 'defocus', 'mixed'}
SHARP = {'sharp', 'sharp_profile'}
TABLES = {'face': 'observations', 'body': 'body_observations'}


def read_labels(db, labels):
    reader = csv.DictReader(labels)
    if not {'kind', 'observation', 'label', 'partition'} <= set(reader.fieldnames or ()):
        raise ValueError('CSV requires kind, observation, label and partition columns.')
    groups = defaultdict(lambda: defaultdict(list))
    scenes, seen = {}, set()
    for row in reader:
        kind, oid, label, partition = ((row[k] or '').strip() for k in ('kind', 'observation', 'label', 'partition'))
        if kind not in TABLES or label not in LABELS or partition not in ('train', 'holdout'):
            raise ValueError(f'Line {reader.line_num}: invalid kind, label or partition.')
        if (kind, oid) in seen:
            raise ValueError(f'Duplicate {kind} observation {oid}.')
        seen.add((kind, oid))
        record = db.execute(f'SELECT s.scope,s.scene,o.quality FROM {TABLES[kind]} o '
                            'JOIN scans s ON s.id=o.scan WHERE o.id=?', (oid,)).fetchone()
        if record is None:
            raise ValueError(f'Unknown {kind} observation {oid}.')
        scope, scene, raw = record
        if scenes.setdefault((scope, scene), partition) != partition:
            raise ValueError(f'Scene {scene} occurs in both partitions.')
        quality = json.loads(raw)
        if kind == 'body' and isinstance(quality, dict):
            quality = quality.get('quality')
        if not isinstance(quality, dict):
            raise ValueError(f'{oid} lacks {kind} quality measurements.')
        method, size = ('faceocc_mask', 112) if kind == 'face' else ('sam_mask', 384)
        if (type(quality.get('sharpness_pixels')) is not int or quality['sharpness_pixels'] < 0
                or quality.get('sharpness_method') != method or quality.get('sharpness_space') != INPUT_SPACE
                or quality.get('sharpness_input_size') != [size, size] or not valid(quality.get('sharpness'))
                or quality['sharpness'] > 100):
            if not isinstance(quality.get('kim_blur'), dict):
                raise ValueError(f'{oid} lacks a current masked {kind} encoder measurement.')
            quality.setdefault('sharpness', 0.)
            quality.setdefault('sharpness_pixels', 0)
        groups[kind][partition].append((label, quality))
    if not groups:
        raise ValueError('No labelled observations.')
    for kind, partitions in groups.items():
        for partition in ('train', 'holdout'):
            classes = {label in SHARP for label, _ in partitions[partition]}
            if len(classes) != 2:
                raise ValueError(f'{kind} {partition} needs both sharp and blurred examples.')
    return groups


def measurements(quality, mode):
    if mode == 'edge_width':
        width = interior_width(quality)
        return ('edge_width', (width,)) if width is not None else ('edge_width_unavailable', ())
    selected = gate_quality(quality, mode)
    if mode == 'legacy' or not estimated(selected):
        return 'overall', (quality['sharpness'],)
    return ('primary' if selected is quality else 'retry'), tuple(selected[key] for key in COMPONENTS)


def fit(rows, fields, max_sharp_reject_rate):
    """Integer floors, inclusive at equality. Count passing samples by suffix sums."""
    if len({label in SHARP for label, _ in rows}) < 2:
        return None
    shape = (101,) * len(fields)
    counts = [np.zeros(shape, dtype=np.int64) for _ in range(2)]
    for label, scores in rows:
        counts[int(label in SHARP)][tuple(int(score) for score in scores)] += 1
    rejected = []
    for histogram in counts:
        passing = histogram
        for axis in range(len(fields)):
            passing = np.flip(np.cumsum(np.flip(passing, axis), axis=axis), axis=axis)
        rejected.append(histogram.sum() - passing)
    blur, sharp = rejected
    allowed = sharp <= max_sharp_reject_rate * counts[1].sum()
    allowed &= blur == blur[allowed].max()
    allowed &= sharp == sharp[allowed].min()
    choices = np.argwhere(allowed)
    # Equal results favour the least restrictive combined thresholds.
    cutoffs = choices[choices.sum(axis=1).argmin()]
    return dict(zip(fields, map(int, cutoffs), strict=True))


def fit_detail(rows, kind, max_sharp_reject_rate, *, texture=False):
    """Fit the enabled integer floors jointly, including the cost of missing evidence."""
    directional = np.arange(101)[:, None]
    regional = np.arange(101 if kind == 'face' else 1)[None, :]
    passing = np.zeros((2, 101 if texture else 1, directional.size, regional.size), dtype=int)
    totals = np.zeros(2, dtype=int)
    for label, quality in rows:
        d = directional_score(quality)
        enabled = directional > 0
        measured = (enabled & (d is not None)) | allows_missing_sharpness(quality, {})
        above_floors = directional <= (100 if d is None else d)
        if kind == 'face' and quality.get('face_profile') is not True:
            r = regional_score(quality)
            enabled = enabled | (regional > 0)
            measured = measured | ((regional > 0) & (r is not None))
            if r is not None:
                above_floors = above_floors & (regional <= r)
        group = int(label in SHARP)
        passing[group, 0] += above_floors & (~enabled | measured)
        if texture:
            t = texture_score(quality)
            if t is None:
                passing[group, 100] += above_floors & measured
            elif t >= 1:
                passing[group, int(t)] += above_floors
        totals[group] += 1
    # Positive texture floors share evidence with the other enabled metrics.
    # Floor zero was counted separately because texture cannot supply evidence there.
    positive = passing[:, :0:-1]
    np.cumsum(positive, axis=1, out=positive)
    blur, sharp = totals[:, None, None, None] - passing
    allowed = sharp <= max_sharp_reject_rate * totals[1]
    allowed &= blur == blur[allowed].max()
    allowed &= sharp == sharp[allowed].min()
    choices = np.argwhere(allowed)
    t, d, r = map(int, choices[choices.sum(axis=1).argmin()])
    result = {'min_directional_sharpness': d}
    if kind == 'face':
        result['min_regional_sharpness'] = r
    if texture:
        result['min_texture_sharpness'] = t
    return result


def fit_width(rows, max_sharp_reject_rate):
    """Fit an inclusive upper limit at .01 encoder px, counting abstentions as passes."""
    widths = {label: sorted(width for name, q in rows if (name in SHARP) == label
                            and (width := interior_width(q)) is not None) for label in (True, False)}
    if not all(widths.values()):
        return {}
    caps = np.arange(1, 1601)/100
    sharp_rejected = len(widths[True])-np.searchsorted(widths[True], caps, side='right')
    blur_rejected = len(widths[False])-np.searchsorted(widths[False], caps, side='right')
    allowed = sharp_rejected <= max_sharp_reject_rate*sum(name in SHARP for name, _ in rows)
    best = blur_rejected[allowed].max()
    # Among equal rejection counts, the widest limit is the most permissive.
    return {'max_edge_width_px': float(caps[allowed & (blur_rejected == best)][-1]) if best else 0.}


def fit_kim(rows, settings, rate):
    """Greedy joint cap search. Always charge unavailable Kim and other gate failures."""
    limits = dict.fromkeys(kim_policy.CAPS, 0.)
    sharp = np.array([label in SHARP for label, _ in rows])
    missed = np.array([not kim_policy.measured(q.get('kim_blur')) or failure(q, settings) is not None
                       for _, q in rows])
    budget = int(rate * sharp.sum())
    if (missed & sharp).sum() > budget:
        return None
    for _ in range(len(limits)):
        best = None
        for key, channel in kim_policy.CAPS.items():
            if limits[key]:
                continue
            values = np.array([kim_policy.score(q.get('kim_blur'), channel) or 0. for _, q in rows])
            # Choose the lowest admissible positive cap, then prefer fewer false rejects.
            remaining = np.sort(values[sharp & ~missed])[::-1]
            room = budget - int((sharp & missed).sum())
            cap = max(float(remaining[room]) if room < len(remaining) else 0., 1e-12)
            extra = (values > cap) & ~missed
            gain = int((extra & ~sharp).sum())
            if not gain:
                continue
            smallest_rejected = values[extra & ~sharp].min()
            cap = max(float(values[values < smallest_rejected].max(initial=0.)), cap)
            trial = missed | (values > cap)
            rank = (gain, -int((trial & sharp).sum()))
            if best is None or rank > best[0]:
                best = rank, key, cap, trial
        if best is None:
            break
        _, key, limits[key], missed = best
    return limits


def score(rows, settings, kind):
    counts, sources = defaultdict(Counter), Counter()
    texture_support = Counter()
    for label, quality in rows:
        counts[label]['total'] += 1
        missing_body_interior = (kind == 'body' and quality['sharpness_pixels'] == 0 and requires_pixels(settings)
                                 and not allows_missing_sharpness(quality, settings))
        counts[label]['rejected'] += int(missing_body_interior or failure(quality, settings) is not None
                                        or kim_policy.failure(quality.get('kim_blur'), settings) is not None)
        if settings['sharpness_mode'] == 'detail':
            count = detail_evidence(quality, settings)
            source = 'detail_disabled' if count is None else 'detail' if count else 'detail_unavailable'
            if kind == 'face' and 'min_texture_sharpness' in settings:
                supported = texture_score(quality) is not None
                texture_support['measured' if supported else 'unavailable'] += 1
        else:
            source, _ = measurements(quality, settings['sharpness_mode'])
        sources[source] += 1
    result = dict(labels=counts, measurements=sources)
    if texture_support:
        result['texture_support'] = texture_support
    return result


def calibrate(groups, data, max_sharp_reject_rate):
    if not 0 <= max_sharp_reject_rate <= 1:
        raise ValueError('Maximum sharp reject rate must be between 0 and 1.')
    report = {}
    for kind, partitions in groups.items():
        settings = data['detection'] if kind == 'face' else data['sapiensid']['collection']
        baseline = {key: settings[key] for key in ('sharpness_mode', 'min_sharpness',
                    'min_focus_sharpness', 'min_motion_sharpness')}
        for key in ('min_directional_sharpness', 'min_regional_sharpness'):
            baseline[key] = settings.get(key, 0.)
        if kind == 'body':
            baseline['max_edge_width_px'] = settings.get('max_edge_width_px', 0.)
        if kind == 'face':
            baseline['profile_min_sharpness'] = settings['profile_min_sharpness']
            baseline['min_texture_sharpness'] = settings.get('min_texture_sharpness', 0.)
        active = {**baseline, **{key: settings.get(key, default) for key, default in kim_policy.DEFAULTS.items()}}
        result = {'configured': dict(settings=active, holdout=score(partitions['holdout'], active, kind))}
        if active['measure_kim_blur']:
            fitted = fit_kim(partitions['train'], active, max_sharp_reject_rate)
            if fitted is None:
                result['kim'] = dict(fitted=None, reason='sharp_rejection_budget_exceeded_without_caps')
            else:
                combined = {**active, **fitted}
                result['kim'] = dict(fitted=fitted, settings=combined,
                    train=score(partitions['train'], combined, kind),
                    holdout=score(partitions['holdout'], combined, kind))
        for mode in (('legacy', 'split', MODE) if kind == 'face' else ('legacy', 'split')):
            overall, split = [], []
            for label, quality in partitions['train']:
                if kind == 'body' and quality['sharpness_pixels'] == 0:
                    continue
                source, scores = measurements(quality, mode)
                if source in ('primary', 'retry'):
                    split.append((label, scores))
                elif legacy_score(quality, baseline) is not None and not (
                        quality.get('face_profile') and baseline.get('profile_min_sharpness') is not None):
                    overall.append((label, scores))
            candidate = dict(baseline, sharpness_mode=mode)
            fitted = {}
            branches = [(overall, ('min_sharpness',))]
            if mode in ('split', MODE):
                branches.append((split, ('min_focus_sharpness', 'min_motion_sharpness')))
            for samples, fields in branches:
                thresholds = fit(samples, fields, max_sharp_reject_rate)
                if thresholds is not None:
                    fitted.update(thresholds)
            candidate.update(fitted)
            result[mode] = dict(fitted=fitted, settings=candidate, train=score(partitions['train'], candidate, kind),
                                holdout=score(partitions['holdout'], candidate, kind))
        fitted = fit_detail(partitions['train'], kind, max_sharp_reject_rate)
        candidate = dict(baseline, sharpness_mode='detail', **fitted)
        if kind == 'face':
            candidate['min_texture_sharpness'] = 0.
        result['detail'] = dict(fitted=fitted, settings=candidate, train=score(partitions['train'], candidate, kind),
                                holdout=score(partitions['holdout'], candidate, kind))
        if kind == 'face' and len({label in SHARP for label, q in partitions['train'] if texture_score(q) is not None}) == 2:
            fitted = fit_detail(partitions['train'], kind, max_sharp_reject_rate, texture=True)
            candidate = {**baseline, 'sharpness_mode': 'detail', **fitted}
            result['detail_texture'] = dict(fitted=fitted, settings=candidate, train=score(partitions['train'], candidate, kind),
                                            holdout=score(partitions['holdout'], candidate, kind))
        if kind == 'body':
            fitted = fit_width(partitions['train'], max_sharp_reject_rate)
            candidate = dict(baseline, sharpness_mode='edge_width', **fitted)
            result['edge_width'] = dict(fitted=fitted, settings=candidate, train=score(partitions['train'], candidate, kind),
                                        holdout=score(partitions['holdout'], candidate, kind))
        report[kind] = result
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('database', type=Path)
    parser.add_argument('labels', type=Path)
    parser.add_argument('--config', type=Path, default=Path('facial_recognition.yml'))
    parser.add_argument('--max-sharp-reject-rate', type=float, default=.05)
    args = parser.parse_args()
    try:
        with closing(sqlite3.connect(args.database.resolve().as_uri()+'?mode=ro', uri=True)) as db:
            db.execute('BEGIN')
            with args.labels.open(encoding='utf-8-sig', newline='') as labels:
                groups = read_labels(db, labels)
        report = calibrate(groups, load(args.config).data, args.max_sharp_reject_rate)
    except (ValueError, sqlite3.Error, OSError) as exc:
        parser.exit(2, f'{exc}\n')
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()

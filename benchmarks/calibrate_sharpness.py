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
from stash_ai.recognition.sharpness_gates import estimated, failure, gate_quality, interior_width, requires_pixels, valid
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
            raise ValueError(f'{oid} lacks a current masked {kind} encoder measurement.')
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
    if mode == 'detail':
        score = quality.get('detail_sharpness')
        return ('detail', (score,)) if valid(score) and score <= 100 else ('detail_unavailable', ())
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


def score(rows, settings, kind):
    counts, sources = defaultdict(Counter), Counter()
    for label, quality in rows:
        counts[label]['total'] += 1
        missing_body_interior = kind == 'body' and quality['sharpness_pixels'] == 0 and requires_pixels(settings)
        counts[label]['rejected'] += int(missing_body_interior or failure(quality, settings) is not None)
        source, _ = measurements(quality, settings['sharpness_mode'])
        sources[source] += 1
    return dict(labels=counts, measurements=sources)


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
        result = {'configured': dict(settings=baseline, holdout=score(partitions['holdout'], baseline, kind))}
        for mode in (('legacy', 'detail', 'split', MODE) if kind == 'face' else ('legacy', 'detail', 'split')):
            overall, split = [], []
            for label, quality in partitions['train']:
                if kind == 'body' and quality['sharpness_pixels'] == 0:
                    continue
                source, scores = measurements(quality, mode)
                if source in ('primary', 'retry'):
                    split.append((label, scores))
                elif not (quality.get('face_profile') and baseline.get('profile_min_sharpness') is not None):
                    # An unavailable detail score passes exactly the disabled floor.
                    overall.append((label, (0,) if source == 'detail_unavailable' else scores))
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

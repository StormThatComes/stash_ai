"""Evaluate labelled face/pose assignments on the same unannotated VTT crops."""
from collections import Counter
import json
import math

from .alignment_audit import _private_directory, _write_json
from .detection_session import detector_factory, open_scene
from .detection_sweep import audit_sweep


def labels(path):
    with path.open('rb') as stream:
        raw = stream.read(4_194_305)
    if len(raw) > 4_194_304:
        raise ValueError('Label file exceeds 4 MiB.')
    rows = json.loads(raw)
    if not isinstance(rows, list) or not 1 <= len(rows) <= 1000:
        raise ValueError('Expected 1..1000 labelled cues.')
    seen = set()
    for item in rows:
        if not isinstance(item, dict) or set(item) != {'scene', 'cue', 'pairs'}:
            raise ValueError('Each cue needs scene, cue and pairs.')
        scene, cue, pairs = str(item['scene']), item['cue'], item['pairs']
        if (not scene.isascii() or not scene.isdecimal() or len(scene) > 20 or int(scene) < 1
                or type(cue) is not int or cue < 0 or (str(int(scene)), cue) in seen
                or not isinstance(pairs, list) or not 1 <= len(pairs) <= 100):
            raise ValueError('Invalid or duplicate labelled cue.')
        scene = str(int(scene))
        seen.add((scene, cue))
        item['scene'] = scene
        for pair in pairs:
            if not isinstance(pair, dict) or 'body' not in pair:
                raise ValueError('Each labelled observation needs a body rectangle.')
            body_only = pair.get('body_only', False)
            if type(body_only) is not bool or body_only == ('face' in pair):
                raise ValueError('Specify a face rectangle or explicitly use body_only=true.')
            for box in ([pair['body']] if body_only else [pair['face'], pair['body']]):
                if (not isinstance(box, list) or len(box) != 4 or
                        not all(type(v) in (float, int) and math.isfinite(v) and v >= 0 for v in box)
                        or box[2] <= box[0] or box[3] <= box[1]):
                    raise ValueError('Boxes must use [left, top, right, bottom] source pixels.')
            samples = pair.get('mask', [])
            if not isinstance(samples, list) or not all(isinstance(s, list) and len(s) == 3 and
                    all(type(v) is int and v >= 0 for v in s[:2]) and type(s[2]) is bool for s in samples):
                raise ValueError('Mask samples must use [x, y, true/false].')
            _check_samples(samples,None,cue)
    return rows


def _check_samples(samples, dimensions, cue):
    seen=set()
    for x,y,truth in samples:
        if type(x) is not int or type(y) is not int or type(truth) is not bool or min(x,y)<0 or (
                dimensions is not None and (x>=dimensions[0] or y>=dimensions[1])):
            raise ValueError(f'Cue {cue} has an invalid mask point ({x}, {y}) outside the source.')
        if (x,y) in seen:
            raise ValueError(f'Cue {cue} has duplicate mask point ({x}, {y}).')
        seen.add((x,y))


def _iou(a, b):
    def area(box):
        return (box[2]-box[0]) * (box[3]-box[1])
    shared = math.prod(max(0, min(a[i+2], b[i+2]) - max(a[i], b[i])) for i in (0, 1))
    return shared / (area(a) + area(b) - shared)


def _matches(pairs, field, boxes):
    # Refuse ties and collisions instead of silently assigning a shared detection.
    indices = []
    for pair in pairs:
        if field=='face' and pair.get('body_only'):
            indices.append(None)
            continue
        scores = [_iou(pair[field], box) for box in boxes]
        best = max(scores, default=0.)
        indices.append(scores.index(best) if best >= .5 and scores.count(best) == 1 else None)
    return [i if indices.count(i) == 1 else None for i in indices]


def evaluate(record, people, pairs):
    from .body_overlap import foreground_mask
    for pair in pairs:
        if pair.get('mask') and not record.get('source_dimensions'):
            raise ValueError('Mask scoring requires source_dimensions.')
        _check_samples(pair.get('mask', []),record.get('source_dimensions'),record.get('cue_index','?'))
    faces = _matches(pairs, 'face', [(x, y, x+w, y+h) for x, y, w, h in
                                      (face['box'] for face in record['faces'])])
    bodies = _matches(pairs, 'body', [p['bounds'] for p in people])
    rows = []
    for pair, face, expected in zip(pairs, faces, bodies, strict=True):
        actual = record['faces'][face]['person_index'] if face is not None else None
        outcome = ('unresolved' if actual is None or expected is None else 'correct' if actual == expected
                   else 'swapped' if actual in bodies else 'wrong_unlabelled')
        if pair.get('body_only'):
            outcome = 'body_found' if expected is not None else 'body_missing'
        count = len(pair.get('mask', []))
        row = dict(face=face, expected=expected, actual=actual, outcome=outcome, mask_available=False,
                   body_found=expected is not None, samples=count, scored=0, unavailable=count, mask_correct=0)
        if expected is not None:
            person = people[expected]
            mask = foreground_mask(person)
            row['mask_available'] = mask is not None
            if mask is not None:
                left, top, right, bottom = person['bounds']
                points = pair.get('mask', [])
                def inside(x, y):
                    return left <= x < right and top <= y < bottom and bool(mask[0][y-top, x-left])
                row.update(mask_area=mask[1], scored=count, unavailable=0,
                           mask_correct=sum(inside(x,y) == truth for x,y,truth in points))
        rows.append(row)
    return rows


def execute(args, config, *, services=None, factory=None):
    from tqdm import tqdm
    from stash_ai.runtime.console import present
    from stash_ai.runtime.report import RunReport
    from .config import load
    from .run import Services
    if not (args.labelled_cues and args.comparison_dir and args.compare_config) or args.scene_id:
        raise ValueError('Use --labelled-cues with --compare-config and --comparison-dir, without --scene-id.')
    rows = labels(args.labelled_cues)
    other = load(args.compare_config, device=args.device, detection_preview=True)
    variants = [(cfg, dict(variant_index=i, parameter='configuration' if i else None,
                           baseline_value='A', value=name)) for i, (name, cfg) in enumerate([('A', config), ('B', other)])]
    target = _private_directory(args.comparison_dir)
    services = services or Services()
    report = RunReport(False, tqdm.write)
    counters = Counter()
    comparisons = []
    links = []
    with present(report, 'off'):
        for item in rows:
            scene, cue, pairs = item['scene'], item['cue'], item['pairs']
            with open_scene(services, config, scene) as source:
                result = audit_sweep(source, variants, scene, cue, target, services, factory or detector_factory,
                                     report, evaluate=lambda record, people: evaluate(record, people, pairs))
            first, second = [frame['evaluation'] for frame in result['frames']]
            for left, right in zip(first, second, strict=True):
                counters[left['outcome'] + '_to_' + right['outcome']] += 1
                for name, row in [('A', left), ('B', right)]:
                    counters[name + '_mask_available'] += int(row['mask_available'])
                    for metric in ('samples', 'scored', 'unavailable', 'mask_correct','body_found'):
                        counters[name + '_' + metric] += row.get(metric, 0)
            comparisons.append(dict(scene=scene, cue=cue, panel=result['file'], A=first, B=second,
                                    fingerprint=result['vtt_source_fingerprint']))
            status = 'changed' if first != second else 'unchanged'
            links.append(f'<li><a href="{result["file"]}">Scene {scene}, cue {cue} ({status})</a></li>')
    for prefix in ('A_', 'B_'):
        hits = counters[prefix+'mask_correct']
        for field, denom in [('accuracy','samples'), ('conditional_accuracy','scored')]:
            total = counters[prefix+denom]
            counters[prefix+field] = hits / total if total else None
    _write_json(target / 'comparison.json', dict(counts=dict(counters), cues=comparisons))
    with (target / 'index.html').open('x', encoding='utf-8') as out:
        out.write('<!doctype html><meta charset="utf-8"><title>Detection A/B</title><h1>A above B</h1><ul>')
        out.writelines(links)
        out.write('</ul>')
    print(json.dumps(dict(counters), sort_keys=True))
    return 0

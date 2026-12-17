"""Compare two or more RF variants on one fixed, unambiguous observation cohort."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from zipfile import ZipFile

from .fixed_controls import cache_profile, location, samples


def read(path, profile=None):
    with ZipFile(path) as archive:
        rows = [r for r in samples(archive) if r['kind'] == 'body']
        cache = {}
        if profile:
            data = json.loads(Path(profile).read_text(encoding='utf-8-sig'))
            run = data['run_diagnostics'].get('review_run')
            if not run or not any(r.get('run') == run for r in json.loads(archive.read('runs.json'))['retained']):
                raise ValueError('Profile does not belong to this export')
            cache = cache_profile(data['inference_profile']['counts'])
    return rows, cache


def detector(row):
    area = (row.get('mask_stats') or {}).get('detector_bounds_area')
    if area and row.get('seconds') is not None:
        return row['scene'], row['cue'], row['seconds'], area


def match(left, right):
    """Match unique dimensions first, then unique residual detector boxes."""
    remaining = [dict(enumerate(rows)) for rows in (left, right)]
    pairs = {}
    for key in (location, detector):
        indexes = [defaultdict(list), defaultdict(list)]
        for rows, index in zip(remaining, indexes):
            for i, row in rows.items():
                if address := key(row):
                    index[address].append(i)
        for address, lhs in indexes[0].items():
            rhs = indexes[1].get(address, ())
            if len(lhs) == len(rhs) == 1:
                pairs[lhs[0]] = remaining[1].pop(rhs[0])
                del remaining[0][lhs[0]]
    return pairs


def outcome(row):
    q = row['quality']
    rf = q.get('rf_quality') or {}
    decision = row.get('decision') or {}
    return dict(valid=rf.get('mask_valid'), pixels=(row.get('mask_stats') or {}).get('mask_pixels'),
                joints=q.get('keypoints'), measured=(q.get('kim') or {}).get('status') == 'measured',
                accepted=bool(row.get('member')), role=decision.get('role'),
                decision=row.get('rejection') or decision.get('reason'), reason=rf.get('reason'),
                skip=rf.get('kim_retry_skip') or rf.get('rerank_skip'), ranking=rf.get('ranking'),
                retained=rf.get('ranked_retained'), sam=rf.get('sam_reason') or
                ('selected' if rf.get('fallback') else 'checked' if rf.get('sam_checked') else None))


def compare(variants):
    base, cache = variants[0]
    matches = [match(base, rows) for rows, _ in variants[1:]]
    common = sorted(set(range(len(base))).intersection(*matches))
    output = []
    for (rows, profile), pairs in zip(variants[1:], matches):
        counts, reasons, changes = Counter(), Counter(), []
        for i in common:
            a, b = outcome(base[i]), outcome(pairs[i])
            for name in ('measured', 'accepted', 'valid'):
                if a[name] is not None and b[name] is not None and a[name] != b[name]:
                    counts[name + ('_gained' if b[name] else '_lost')] += 1
            if a['valid'] and b['valid'] and a['pixels'] and b['pixels']:
                counts['smaller' if a['pixels'] > b['pixels'] else
                       'larger' if a['pixels'] < b['pixels'] else 'same_area'] += 1
            if (b['ranking'] or {}).get('changed'):
                counts['reranked'] += 1
            if a['accepted'] and b['accepted'] and base[i]['member'] != pairs[i]['member']:
                counts['owner_id_changed'] += 1
            reasons[(a['reason'] or 'clear') + '/' + (b['reason'] or 'clear')] += 1
            if a != b:
                changes.append(dict(scene=base[i]['scene'], cue=base[i]['cue'],
                                    sample=base[i]['id'], before=a, after=b))
        output.append(dict(total=len(rows), unmatched=len(rows)-len(pairs), counts=counts,
                           reason_transitions=reasons, cache=profile,
                           equal_cache_counts=cache == profile if cache and profile else None,
                           changes=changes))
    return dict(baseline=len(base), matched=len(common), baseline_cache=cache, variants=output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archives', nargs='+')
    parser.add_argument('--profiles', nargs='+')
    args = parser.parse_args()
    if len(args.archives) < 2 or (args.profiles and len(args.profiles) != len(args.archives)):
        parser.error('Supply at least two archives and optionally one profile per archive')
    print(json.dumps(compare([read(p, args.profiles[i] if args.profiles else None)
                              for i, p in enumerate(args.archives)]), sort_keys=True, indent=2))

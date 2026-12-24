"""Compare body measurements without using outcomes to resolve ambiguous pairs."""
import argparse
from collections import Counter, defaultdict
import json
from zipfile import ZipFile

from .fixed_controls import samples


def index(rows):
    by_key = defaultdict(list)
    missing = []
    for row in rows:
        if row['kind'] != 'body' or not row.get('contract_matches_current', True):
            continue
        control = row.get('control') or {}
        if not control.get('frame') or not control.get('detector'):
            missing.append(row['id'])
            continue
        loc = control['frame'], tuple(control['detector'])
        measurement = dict(kim=(row.get('quality') or {}).get('kim'), pose=control.get('pose'),
                           crop=control.get('crop'), pixels=control.get('pixels'),
                           area=(row.get('mask_stats') or {}).get('mask_pixels'))
        by_key[loc].append((row['id'], measurement))
    return by_key, missing


def compare(before, after):
    left, missing_left = index(before)
    right, missing_right = index(after)
    changes, review, matches = Counter(), [], []
    availability = defaultdict(Counter)
    any_change = Counter()
    for loc in sorted(left.keys() | right.keys()):
        old, new = left[loc], right[loc]
        if len(old) != 1 or len(new) != 1:
            review.append(dict(reason='ambiguous' if max(len(old), len(new)) > 1 else 'unmatched',
                               before=[i for i, _ in old], after=[i for i, _ in new]))
            continue
        (a, x), (b, y) = old[0], new[0]
        changed = []
        for k, old_value in x.items():
            value = y[k]
            if old_value != value:
                any_change[k] += 1
            if old_value is None or value is None:
                state = 'both_missing' if old_value is value else 'gained' if old_value is None else 'lost'
            else:
                state = 'same' if old_value == value else 'changed'
                if state == 'changed':
                    changed.append(k)
            availability[k][state] += 1
        changes.update(changed)
        matches.append(dict(before=a, after=b, changed=changed,
                            unavailable=[k for k in x if x[k] is None or y[k] is None]))
    return dict(matched=len(matches), changes=changes, availability=dict(availability), record_changes=any_change, matches=matches, review=review,
                missing_locator=dict(before=missing_left, after=missing_right))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('before')
    parser.add_argument('after')
    args = parser.parse_args()
    with ZipFile(args.before) as left, ZipFile(args.after) as right:
        print(json.dumps(compare(samples(left), samples(right)), sort_keys=True))

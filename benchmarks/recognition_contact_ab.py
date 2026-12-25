"""Read-only comparison of retained, explicitly aligned subject labels in two runs."""
from argparse import ArgumentParser
from contextlib import closing
from pathlib import Path
import json

from stash_ai.recognition.contact_measurements import compare
from stash_ai.recognition.fragmentation_report import _open_readonly


def rows(database, labels):
    # Independent subject keys can be supplied even if detector boxes changed.
    result = {}
    with closing(_open_readonly(database)) as db:
        for key, oid in labels.items():
            row = db.execute('SELECT s.scene,b.cue,b.quality,b.rejected FROM body_observations b '
                             'JOIN scans s ON s.id=b.scan WHERE b.id=?', (oid,)).fetchone()
            if row is None:
                raise ValueError('Unknown body observation in alignment file.')
            q = json.loads(row[2])['quality']
            review = q.get('contact_review')
            if not review:
                raise ValueError('Missing retained contact review. Collect both runs with diagnostics enabled.')
            result[key] = dict(review, scene=row[0], cue=row[1], rejected=row[3],
                               attempts=(q.get('rf_quality') or {}).get('attempts'),
                               probe=q.get('foreground_probe'), kim=q.get('kim_blur'))
    return result


def compare_runs(a,b):
    pairs, subjects = [], []
    for key in sorted(set(a)|set(b)):
        def summary(data):
            if key not in data:
                return None
            return {k:v for k,v in data[key].items() if k != 'kim'}
        subjects.append(dict(subject=key, a=summary(a), b=summary(b)))
        if key in a and key in b:
            if any(a[key][k]!=b[key][k] for k in ('scene','cue')):
                raise ValueError('Cannot compare subjects from different source cues.')
            pairs.append((a[key],b[key]))
    return dict(subjects=subjects, missing_a=len(b.keys()-a.keys()), missing_b=len(a.keys()-b.keys()),
                kim=compare(pairs))


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ('db_a','labels_a','db_b','labels_b'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    def read(db,path):
        labels = json.loads(path.read_text(encoding='utf-8-sig'))
        if not isinstance(labels, dict) or len(set(labels.values())) != len(labels):
            raise ValueError('Use unique source sample keys mapped to distinct body IDs.')
        return rows(db, labels)
    print(json.dumps(compare_runs(read(args.db_a,args.labels_a), read(args.db_b,args.labels_b)),
                     allow_nan=False,indent=2))


if __name__ == '__main__':
    main()

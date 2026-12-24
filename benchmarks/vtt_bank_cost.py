"""Read-only input dependency and disputed-bank sensitivity review for VTT exports."""
import argparse
from collections import Counter, defaultdict
import json
from zipfile import ZipFile

from .fixed_controls import samples
from stash_ai.recognition.bank_stability import unstable


def review(path, batch=16):
    if batch < 1:
        raise ValueError('Batch size must be positive')
    by_scene = defaultdict(Counter)
    statuses, gaps = Counter(), Counter()
    sensitivity = defaultdict(Counter)
    with ZipFile(path) as archive:
        goals = json.loads(archive.read('goals.json'))
        groups = {r['identity']:g['index'] for g in goals['groups'] for r in g['members']}
        denied = {(entry['group'],i) for entry in goals.get('observation_exclusions',())
                  for i in entry.get('physical_sample') or entry.get('requested',())}
        for row in samples(archive):
            if row['kind']!='body':
                continue
            d, q = row.get('decision') or {}, row.get('quality') or {}
            bank = d.get('paired_banks') or {}
            if bank:
                statuses[bank['status']] += 1
                gaps.update(bank.get('deficiencies',{}))
            if (q.get('foreground_probe') or {}).get('extra_calls'):
                # Unknown consumers are never a license to discard a durable vector.
                use = ('anchor' if d.get('role')=='anchor' else
                       'decision' if (d.get('outside_shot') or d.get('separated_probe') or bank
                                      or d.get('reason') in ('frozen_face_body_bank','joint_body_claim')) else
                       'review')
                by_scene[row['scene']][use] += 1
            if d.get('reason')!='frozen_face_body_bank' or d.get('status')!='accepted':
                continue
            vote = d.get('owner_probe') or {}
            risk = (q.get('box_overlap') or 0)>=.50 or (d.get('track_blocker') or {}).get('reason')=='unresolved_partner'
            value = (d.get('measurements') or {}).get('score')
            owner = d.get('owner') or row.get('member')
            signals = []
            if risk and value is not None:
                signals.extend(f'contact_below_{threshold}' for threshold in (.075,.10) if value<threshold)
            if unstable(vote,owner):
                signals.append('unstable.'+(d.get('bank_stability') or {}).get('neighbors','unmeasured'))
            if vote.get('status')=='changed':
                signals.append('domain_disagreement')
            for signal in signals:
                counts = sensitivity[signal]
                counts['flagged'] += 1
                counts['denied'] += int((groups.get(row.get('member')),row['id']) in denied)
                counts['rival_present'] += int(bool((d.get('measurements') or {}).get('rival')))
    for counts in by_scene.values():
        counts['review_batches_if_deferred'] = (counts['review']+batch-1)//batch
    return dict(diagnostic_only=True, batch=batch, inputs=Counter({key:sum(c[key] for c in by_scene.values()) for key in ('anchor','decision','review','review_batches_if_deferred')}),
                by_scene=dict(by_scene), paired_status=statuses, missing=gaps, thresholds=dict(sensitivity))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive')
    parser.add_argument('--batch',type=int,default=16)
    args=parser.parse_args()
    print(json.dumps(review(args.archive,args.batch),indent=2))

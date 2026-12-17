"""Join per-detection anchor ablations to an optional SQLite assignment replay."""
import argparse
from collections import Counter
import json
from zipfile import ZipFile

from .fixed_controls import samples
from .replay_body_exclusions import trial


def review(rows, excluded, anchor, groups=None):
    from stash_ai.recognition.builder_review import probe_warning
    selected = next((r for r in rows if r['id'] == anchor), None)
    if not selected or not selected.get('member') or (selected.get('decision') or {}).get('role') != 'anchor':
        raise ValueError('Choose an assigned body anchor from the scene.')
    first = selected['decision'].get('owner_probe') or {}
    forward = {(first.get(d) or {}).get('owner') for d in ('full', 'masked')}
    counts, details = Counter(), []
    for row in rows:
        decision = row.get('decision') or {}
        probe = decision.get('owner_probe') or {}
        tested, votes = [], {}
        for domain in ('full', 'masked'):
            before = probe.get(domain) or {}
            after = before.get('without_anchor') or {}
            if not row.get('member') or before.get('owner') != selected['member'] or before.get('owner') == row['member']:
                continue
            status = ('unmeasured' if after.get('witness') != anchor else
                      'lost' if not after.get('owner') else 'changed' if after.get('changed') else 'unchanged')
            votes[domain] = dict(before=before.get('owner'), status=status,
                                 after=after.get('owner') if status != 'unmeasured' else None)
            tested.append(status)
        members = (groups or {}).get(row.get('member'), set())
        opposed = len(tested) == 2 and forward == {row.get('member')}
        warning = opposed and bool(members) and probe_warning(probe, row['member'], members) == 'Both votes outside group'
        if len(tested) == 2:
            status = tested[0] if tested[0] == tested[1] else 'mixed'
            counts['both_' + status] += 1
            if opposed:
                counts['reverse_both'] += 1
            if warning:
                counts['reverse_warnings'] += 1
                counts['warnings_' + status] += 1
        if votes or row['cue'] == selected['cue'] or row['id'] in excluded:
            details.append(dict(observation=row['id'], cue=row['cue'], member=row.get('member'),
                                excluded=row['id'] in excluded, role=decision.get('role'),
                                reverse=opposed, warning=warning, votes=votes))
    return dict(diagnostic_only=True, anchor=anchor, counts=counts, detections=details)


def run(archive, scene, cue, anchor=None, config=None):
    with ZipFile(archive) as report:
        rows = [r for r in samples(report) if r['kind']=='body' and r['scene']==str(scene)]
        goals = json.loads(report.read('goals.json'))
        groups = {}
        for group in goals['groups']:
            members = {m['identity'] for m in group['members']}
            groups.update(dict.fromkeys(members, members))
        excluded = {i for entry in goals['observation_exclusions']
                    for i in entry['physical_sample']}
    detections = [r for r in rows if r['cue'] == cue]
    options = [r['id'] for r in detections if (r.get('decision') or {}).get('role') == 'anchor'
               and (not anchor or r['id'] == anchor)]
    if not options and detections and not anchor and config is None:
        return dict(diagnostic_only=True, status='no_anchor', detections=[
            dict(observation=r['id'], member=r.get('member'), excluded=r['id'] in excluded,
                 probe=(r.get('decision') or {}).get('owner_probe')) for r in detections])
    if len(options) != 1:
        raise ValueError('Choose one detection with --anchor from ' + str(options))
    result = review(rows, excluded, options[0], groups)
    if config is not None:
        # Production replay keeps co-presence checks and all the original observations.
        result['assignments'] = trial(config, archive, anchors=options)
    return result


if __name__ == '__main__':
    from stash_ai.recognition.config import load
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive')
    parser.add_argument('scene')
    parser.add_argument('cue', type=int)
    parser.add_argument('--anchor')
    parser.add_argument('--config')
    parser.add_argument('--database')
    args = parser.parse_args()
    if bool(args.config) != bool(args.database):
        parser.error('Supply --config and --database together.')
    cfg = load(args.config, database=args.database) if args.config else None
    print(json.dumps(run(args.archive, args.scene, args.cue, args.anchor, cfg), indent=2))

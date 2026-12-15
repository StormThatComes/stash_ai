"""Compare local report-fragmentation archives without extracting or publishing their contents."""
import argparse
from collections import Counter
import hashlib
import json
from zipfile import ZipFile


def inventory(path):
    if __package__:
        from .bank_rivals import BankRivals
    else:
        from bank_rivals import BankRivals
    counts, decisions, contact = Counter(), {}, Counter()
    coverage, claims, links, addresses = set(), set(), [], {}
    with ZipFile(path) as archive:
        goals = json.loads(archive.read('goals.json'))
        rivals = BankRivals(goals)
        scenes = json.loads(archive.read('scenes.json'))
        summary = json.loads(archive.read('summary.json'))
        if summary['kind'] != 'recognition_fragmentation_review':
            raise ValueError('Expected a fragmentation review')
        with archive.open('observations.jsonl') as stream:
            for line in stream:
                row = json.loads(line)
                if not row.get('contract_matches_current', True):
                    continue
                rivals.observe(row)
                place = row['scene'], row['cue']
                addresses[row['id']] = (*place, row['kind'])
                decision = row.get('decision') or {}
                owner = row.get('member')
                if owner:
                    coverage.add(place)
                    counts[row['kind']] += 1
                    if row['kind'] == 'body':
                        claims.add((*place, owner))
                if row['kind'] == 'face' and owner:
                    decisions[row['id']] = owner
                if decision.get('reason') == 'unconfirmed_contact_face':
                    check = decision.get('contact_confirmation') or {}
                    contact['withheld'] += 1
                    contact['reason.' + (check.get('reason') or 'unknown')] += 1
                    if check.get('temporal', {}).get('reason') == 'temporal_identity_conflict':
                        contact['temporal_conflicts'] += 1
                    links.append((place, row.get('face')))
    contact['other_body_same_owner'] = sum((*place, decisions.get(face)) in claims for place, face in links)
    groups = {g['index']: sorted(p for m in g['members'] + g.get('excluded_members', [])
                                 for p in m['requested_performers']) for g in goals['groups']}
    missing = set()

    def address(key):
        if key not in addresses:
            missing.add(key)
        return addresses.get(key)

    def labels(entry):
        return [groups[entry['group']], entry['scene'],
                sorted((address(i) for i in entry.get('requested', [])), key=str)]

    # Match the requested plan, never the number of people produced by the new run.
    inputs = dict(scenes=sorted((s['scene'], s.get('total'), s.get('complete')) for s in scenes),
                  groups=sorted(groups.values()), policy=goals.get('policy'),
                  cast=sorted((c['scene'], c['maximum']) for c in goals['complete_cast']),
                  splits=sorted(([x['performer'], sorted(map(address, x['different_people']), key=str)]
                                 for x in goals['splits']), key=str),
                  pairs=sorted(([address(t['face']), address(t['body'])] for t in goals['physical_pairs']), key=str))
    for k in ('scene_exclusions', 'observation_exclusions', 'positive_observations'):
        inputs[k] = sorted(map(labels, goals[k]), key=str)
    fingerprint = hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()
    metrics = dict(covered_cues=len(coverage), **counts, excess=summary['excess_fragments'],
                   fragmented_groups=summary['fragmented_groups'],
                   within_scene=sum(g['within_scene_excess'] for g in goals['groups']),
                   boundaries=sum(len(s.get('fragment_boundaries', [])) for s in scenes))
    return dict(plan=fingerprint, missing_labels=len(missing), scenes=len(scenes),
                incomplete=sum(not s.get('complete') or s.get('superseded_since_run', False) for s in scenes),
                metrics=metrics, contact=dict(contact), bank_rivals=rivals.report())


def compare(before, after):
    aligned = (before['plan'] == after['plan'] and
               not any(s['missing_labels'] or s['incomplete'] for s in (before, after)))
    result = dict(baseline=before, candidate=after, same_label_locations=aligned)
    if aligned:
        result['delta'] = {field: {k: after[field].get(k, 0) - before[field].get(k, 0)
                                   for k in sorted(before[field].keys() | after[field].keys())}
                           for field in ('metrics', 'contact')}
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline')
    parser.add_argument('candidate', nargs='?')
    parser.add_argument('--fixed-controls', action='store_true',
                        help='Replay split, exclusion and positive labels even after goal edits.')
    args = parser.parse_args()
    base = inventory(args.baseline)
    result = compare(base, inventory(args.candidate)) if args.candidate else base
    if args.fixed_controls:
        from benchmarks.fixed_controls import freeze, evaluate
        from benchmarks.builder_controls import freeze_builder, evaluate_builder
        builder = freeze_builder(args.baseline)
        result['frozen_builder'] = dict(baseline=evaluate_builder(builder, args.baseline),
                                        candidate=evaluate_builder(builder, args.candidate or args.baseline))
        frozen = freeze(args.baseline)
        result['frozen_splits'] = dict(baseline=evaluate(frozen,args.baseline),
                                       candidate=evaluate(frozen,args.candidate or args.baseline))
    print(json.dumps(result, indent=2, sort_keys=True))

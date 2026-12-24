"""Compare fixed Builder cohorts and flag ownership changes for review, never relabel."""
import argparse
from collections import Counter, defaultdict
import json
from zipfile import ZipFile

from benchmarks.builder_cohort import audit
from benchmarks.fixed_controls import samples, location
from stash_ai.recognition.builder_review import probe_warning


def read(path):
    with ZipFile(path) as archive:
        goals = json.loads(archive.read('goals.json'))
        groups = {m['identity']:g['index'] for g in goals['groups'] for m in g['members']}
        excluded = {(x,e['group']) for e in goals['observation_exclusions']
                    for x in e.get('physical_sample') or e.get('requested',())}
        rows,counts,occupied = {},Counter(),defaultdict(list)
        for row in samples(archive):
            member = row.get('member')
            group = groups.get(member)
            address = location(row)
            item = dict(group=group,member=member,id=row['id'],kind=row['kind'],scene=row['scene'],
                        cue=row['cue'],strict=row.get('strict_authority'),excluded=(row['id'],group) in excluded,kim=row['quality'].get('kim'))
            if address:
                counts[address] += 1
                rows[address] = item
            if member:
                occupied[row['scene'],row['cue'],row['kind'],group if group is not None else member].append(item)
                item['probe']=(row.get('decision') or {}).get('owner_probe')
    return groups,rows,counts,occupied


def compare(before,after,holdout=None):
    _,old,counts,previous=read(before)
    groups,new,totals,occupied=read(after)
    matches=[]
    detection_changes = Counter()
    for location_key,left in old.items():
        right=new.get(location_key)
        if location_key[2:4] == ('body','vtt'):
            if not right or counts[location_key]!=1 or totals[location_key]!=1:
                detection_changes['missing_or_ambiguous'] += 1
            else:
                phase = 'same_measurement' if left['kim']==right['kim'] else 'changed_measurement'
                state = ('retained' if left['member'] and right['member'] else
                         'lost' if left['member'] else 'gained' if right['member'] else 'both_missing')
                detection_changes[phase+'.'+state] += 1
        if not right or counts[location_key]!=1 or totals[location_key]!=1 or left['kim']!=right['kim']:
            continue
        if (left['group'] is not None and left['member'] and right['member']
                and not left['excluded'] and not right['excluded']):
            matches.append((left,right))
    old_ids,new_ids=defaultdict(set),defaultdict(set)
    flags=defaultdict(set)
    for left,right in matches:
        group=left['group']
        old_ids[group].add(left['member'])
        new_ids[group].add(right['member'])
    metrics = audit(matches, previous, occupied, flags)
    owners=defaultdict(set)
    for owner,group in groups.items():
        owners[group].add(owner)
    from stash_ai.recognition.probe_redirects import redirects, normalized
    with ZipFile(after) as archive:
        catalogue = json.loads(archive.read('catalogue.json')) if 'catalogue.json' in archive.namelist() else {}
    aliases = redirects(catalogue.get('global_body_audit', {}).get('last_reconciliation', {}))
    translated = Counter()
    review=[]
    for records in occupied.values():
        for row in records:
            reasons=flags[row['id']]
            if len(records)>1:
                reasons.add('multiple_'+row['kind'])
            original = row.get('probe')
            probe = normalized(original, aliases)
            if (probe != original and probe_warning(original, row['member'], owners[row['group']])
                    == 'Both votes outside group'):
                votes = [(probe.get(k) or {}).get('owner') for k in ('full', 'masked')]
                outcome = ('owner' if all(v == row['member'] for v in votes) else
                           'group' if all(v in owners[row['group']] for v in votes) else 'unresolved')
                translated[outcome] += 1
            if warning:=probe_warning(probe,row['member'],owners[row['group']]):
                reasons.add(warning)
            if reasons:
                review.append(dict(scene=row['scene'],cue=row['cue'],observation=row['id'],
                    group=row['group'],excluded=row['excluded'],reasons=sorted(reasons)))
    from .review_holdout import coverage, exclusions, split_gate
    metrics['vtt_detections'] = dict(detection_changes)
    metrics['coverage'] = dict(before=coverage(old,counts,new,totals), after=coverage(new,totals,old,counts))
    metrics['exclusions'] = exclusions(before,after)
    extra = []
    if holdout:
        with open(holdout, encoding='utf8') as stream:
            manifest = json.load(stream)
            extra = [[(tuple(loc),kim,count) for loc,kim,count in pair] for pair in manifest['pairs']]
        held = set(manifest['excluded_members'])
        excluded_groups = {a['group'] for a,b in matches if a['member'] in held or b['member'] in held}
        if not excluded_groups:
            raise ValueError('Holdout owners could not be resolved. Recreate controls on this catalogue.')
        metrics['tuning'] = audit([pair for pair in matches if pair[0]['group'] not in excluded_groups],
                                  {}, {}, defaultdict(set))['continuity']
        metrics['held_groups'] = sorted(excluded_groups)
    from .core_owner_review import review as review_cores
    metrics['final_body_cores'] = review_cores(after)
    metrics['split_gate'] = split_gate(before,after,extra)
    from .builder_controls import freeze_builder, evaluate_builder
    frozen = freeze_builder(before, hold_episodes=True)
    results = [evaluate_builder(frozen, path) for path in (before,after)]
    from .builder_controls import transitions
    metrics['frozen_labels'] = dict(sha256=results[0]['control_sha256'],
        transitions=transitions(*results),
        before=results[0]['counts'], after=results[1]['counts'],
        has_positives=any(kind=='positive_observations' for kind, *_ in frozen['labels']),
        verified_gains=sum(a['kind']=='positive_observations' and a['outcome']=='violation'
            and b['outcome']=='satisfied' for a,b in zip(results[0]['controls'],results[1]['controls'])),
        lost_positives=sum(a['kind']=='positive_observations' and a['outcome']=='satisfied'
            and b['outcome']!='satisfied' for a,b in zip(results[0]['controls'],results[1]['controls'])))
    return dict(matched=len(matches),before_excess=sum(len(v)-1 for v in old_ids.values()),
                after_excess=sum(len(v)-1 for v in new_ids.values()),groups=len(old_ids),
                warnings=review, redirected_probes=dict(translated), **metrics)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('before')
    parser.add_argument('after')
    parser.add_argument('--holdout')
    args=parser.parse_args()
    result = compare(args.before,args.after,args.holdout)
    print(json.dumps(result,indent=2))
    if args.holdout and not result['split_gate']['passed']:
        raise SystemExit(2)

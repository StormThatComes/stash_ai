"""Compare fixed Builder cohorts and flag ownership changes for review, never relabel."""
import argparse
from collections import Counter, defaultdict
import json
from zipfile import ZipFile

from benchmarks.fixed_controls import samples, location
from stash_ai.recognition.builder_review import probe_warning


def read(path):
    with ZipFile(path) as archive:
        goals = json.loads(archive.read('goals.json'))
        groups = {m['identity']:g['index'] for g in goals['groups'] for m in g['members']}
        excluded = {x for e in goals['observation_exclusions'] for x in e['physical_sample']}
        rows,counts,occupied = {},Counter(),defaultdict(list)
        for row in samples(archive):
            member = row.get('member')
            group = groups.get(member)
            address = location(row)
            item = dict(group=group,member=member,id=row['id'],kind=row['kind'],scene=row['scene'],
                        cue=row['cue'],excluded=row['id'] in excluded,kim=row['quality'].get('kim'))
            if address:
                counts[address] += 1
                rows[address] = item
            if member:
                occupied[row['scene'],row['cue'],row['kind'],group if group is not None else member].append(item)
                item['probe']=(row.get('decision') or {}).get('owner_probe')
    return groups,rows,counts,occupied


def compare(before,after):
    _,old,counts,_=read(before)
    groups,new,totals,occupied=read(after)
    matches=[]
    movement=Counter()
    for location_key,left in old.items():
        right=new.get(location_key)
        if not right or counts[location_key]!=1 or totals[location_key]!=1 or left['kim']!=right['kim']:
            continue
        if (left['group'] is not None and left['member'] and right['member']
                and not left['excluded'] and not right['excluded']):
            matches.append((left,right))
            if right['group'] is not None:
                movement[left['group'],right['group']]+=1
    old_ids,new_ids=defaultdict(set),defaultdict(set)
    flags=defaultdict(set)
    for left,right in matches:
        group=left['group']
        old_ids[group].add(left['member'])
        new_ids[group].add(right['member'])
        votes=Counter({b:n for (a,b),n in movement.items() if a==group})
        if votes:
            top=votes.most_common(2)
            if len(top)==2 and top[0][1]==top[1][1]:
                flags[right['id']].add('ambiguous_group_mapping')
            elif right['group'] is not None and right['group']!=top[0][0]:
                flags[right['id']].add('group_changed')
    owners=defaultdict(set)
    for owner,group in groups.items():
        owners[group].add(owner)
    review=[]
    for records in occupied.values():
        for row in records:
            reasons=flags[row['id']]
            if len(records)>1:
                reasons.add('multiple_'+row['kind'])
            if warning:=probe_warning(row.get('probe'),row['member'],owners[row['group']]):
                reasons.add(warning)
            if reasons:
                review.append(dict(scene=row['scene'],cue=row['cue'],observation=row['id'],
                    group=row['group'],excluded=row['excluded'],reasons=sorted(reasons)))
    return dict(matched=len(matches),before_excess=sum(len(v)-1 for v in old_ids.values()),
                after_excess=sum(len(v)-1 for v in new_ids.values()),groups=len(old_ids),
                warnings=review)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('before')
    parser.add_argument('after')
    args=parser.parse_args()
    print(json.dumps(compare(args.before,args.after),indent=2))

"""Replay frozen split controls on another export without assuming stable IDs."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from zipfile import ZipFile


from stash_ai.recognition.review_locations import Addresses, location, measurement_change, source_key


def samples(archive):
    for line in archive.open('observations.jsonl'):
        row = json.loads(line)
        if row.get('contract_matches_current',True):
            yield row


def freeze(path):
    with ZipFile(path) as archive:
        goals = json.loads(archive.read('goals.json'))
        groups = [g['different_people'] for g in goals['splits']]
        wanted = {oid for group in groups for oid in group}
        by_id, counts, addresses = {}, Counter(), Addresses()
        for row in samples(archive):
            loc = location(row)
            counts[loc] += 1
            addresses.add(row,loc)
            if row['id'] in wanted:
                by_id[row['id']] = (loc, (row.get('quality') or {}).get('kim'))
        return [[(addresses.freeze(by_id[oid][0]),by_id[oid][1],counts[by_id[oid][0]]) if oid in by_id else (None,None,0)
                 for oid in group] for group in groups]


def evaluate(frozen, path):
    addresses = Addresses()
    wanted = {loc[:9] for group in frozen for loc,_,_ in group if loc}
    sources = {loc[10:] for group in frozen for loc,_,_ in group if loc and len(loc)>10}
    matched = defaultdict(list)
    with ZipFile(path) as archive:
        for row in samples(archive):
            loc = location(row)
            if loc in wanted or source_key(row) in sources:
                addresses.add(row,loc)
                matched[loc].append((row.get('member'),(row.get('quality') or {}).get('kim')))
    outcomes = []
    for group in frozen:
        owners, flags = [], set()
        for loc, kim, count in group:
            loc = addresses.resolve(loc,matched)
            if not loc or not matched.get(loc):
                flags.add('missing')
            elif count!=1 or len(matched[loc])!=1:
                flags.add('ambiguous')
            else:
                owner, current = matched[loc][0]
                if current != kim:
                    flags.add('changed_measurement')
                elif not owner:
                    flags.add('unassigned')
                else:
                    owners.append(owner)
        if len(owners)!=len(set(owners)):
            outcome='collision'
        elif flags or len(owners)<2:
            outcome='unscored'
        else:
            outcome='separated'
        outcomes.append(dict(locations=[loc[:3] if loc else None for loc,_,_ in group],
                             outcome=outcome, flags=sorted(flags)))
    return dict(control_sha256=sha256(json.dumps(frozen, sort_keys=True).encode()).hexdigest(),
                counts=dict(Counter(row['outcome'] for row in outcomes)), controls=outcomes)


def cache_profile(counts):
    stages = {}
    for name in ('raw_pmpose','person_detection','kim_measurement','body_embedding','body_quality'):
        key = 'inference_'+name
        hits, misses = (counts.get(key+suffix,0) for suffix in ('_hits','_misses'))
        if hits+misses:
            stages[name]=dict(hits=hits,misses=misses,hit_fraction=hits/(hits+misses))
    return stages

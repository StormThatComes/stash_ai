"""Replay frozen Builder labels through independently matched, unlabelled witnesses."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from zipfile import ZipFile

from benchmarks.fixed_controls import location, samples


def _index(path, addresses=None):
    rows, counts = {}, Counter()
    with ZipFile(path) as archive:
        for row in samples(archive):
            loc = location(row)
            counts[loc] += 1
            if addresses is not None:
                addresses.add(row, loc)
            rows[row['id']] = loc, (row.get('quality') or {}).get('kim'), row.get('member')
    return rows, counts


def freeze_builder(path, *, hold_episodes=False):
    with ZipFile(path) as archive:
        goals = json.loads(archive.read('goals.json'))
    from .fixed_controls import Addresses
    addresses = Addresses()
    rows, counts = _index(path, addresses)
    groups = {m['identity']: g['index'] for g in goals.get('groups', ())
              for m in g['members'] + g.get('excluded_members', [])}
    labels, held = [], set()
    scenes = {(item['group'], item['scene']) for item in goals.get('scene_exclusions', ())}

    def address(oid):
        loc, kim, _ = rows.get(oid, (None, None, None))
        return addresses.freeze(loc), kim, counts[loc]

    for kind in ('observation_exclusions', 'positive_observations'):
        for item in goals.get(kind, ()):
            ids = item.get('physical_sample') or item['requested']
            held.update(ids)
            labels.append((kind, item['group'], item.get('scene'), [address(i) for i in ids]))
    if hold_episodes and held:
        # Keep the entire labelled shot and its immediate neighbours out of witness transfer.
        with ZipFile(path) as archive:
            blocked = {(r['scene'], r['cue']+d) for r in samples(archive) if r['id'] in held
                       for d in (-1,0,1)}
            shots = {(r['scene'],r['view_shot']) for r in samples(archive)
                     if (r['scene'],r['cue']) in blocked and r.get('view_shot') is not None}
            held.update(r['id'] for r in samples(archive) if (r['scene'],r['cue']) in blocked
                        or (r['scene'],r.get('view_shot')) in shots)
    for group, scene in sorted(scenes):
        # Also keep the offending samples: losing them is not proof of correction.
        previous = [address(i) for i, (loc, _, owner) in rows.items()
                    if loc and loc[0] == scene and groups.get(owner) == group]
        labels.append(('scene_exclusions', group, scene, previous))
    witnesses = [(groups[owner], address(i)) for i, (loc, _, owner) in rows.items()
                 if i not in held and loc and owner in groups and (groups[owner], loc[0]) not in scenes]
    return dict(labels=labels, witnesses=witnesses)


def evaluate_builder(frozen, path):
    from .fixed_controls import Addresses
    index = Addresses()
    rows, counts = _index(path,index)
    current = {loc: (kim, owner) for loc, kim, owner in rows.values() if loc}
    scenes = defaultdict(set)
    for loc, _, owner in rows.values():
        if loc and owner:
            scenes[loc[0]].add(owner)

    def match(address, *, tally=False):
        loc, kim, count = address
        loc = index.resolve(loc,current)
        if not loc or loc not in current:
            return None, 'missing'
        if count != 1 or counts[loc] != 1:
            return None, 'ambiguous'
        measurement, owner = current[loc]
        if tally:
            from .fixed_controls import measurement_change
            availability[measurement_change(kim,measurement)] += 1
        if kim != measurement:
            return None, 'changed_measurement'
        return (owner, None) if owner else (None, 'unassigned')

    mapping = defaultdict(set)
    for group, address in frozen['witnesses']:
        owner, _ = match(address)
        if owner:
            mapping[owner].add(group)
    controls, totals = [], defaultdict(Counter)
    availability = Counter()
    for kind, group, scene, addresses in frozen['labels']:
        owners, flags = set(), set()
        for address in addresses:
            owner, flag = match(address,tally=True)
            if flag:
                flags.add(flag)
            else:
                owners.add(owner)
        if kind == 'scene_exclusions':
            owners.update(scenes[scene])
        if not owners:
            flags.add('no_assignment')
        violation = False
        for owner in owners:
            targets = mapping[owner]
            if len(targets) != 1:
                flags.add('mixed_owner' if targets else 'unknown_owner')
            elif (group in targets) != (kind == 'positive_observations'):
                violation = True
        outcome = 'violation' if violation else 'unscored' if flags else 'satisfied'
        totals[kind][outcome] += 1
        controls.append(dict(kind=kind, group=group, scene=scene, outcome=outcome, flags=sorted(flags),
                             locations=[loc[:3] if loc else None for loc, _, _ in addresses]))
    return dict(control_sha256=sha256(json.dumps(frozen, sort_keys=True).encode()).hexdigest(),
                counts=dict(totals), controls=controls, measurement_availability=dict(availability))


def transitions(before, after):
    """Compare the same frozen labels and keep loss of coverage explicit."""
    if before['control_sha256'] != after['control_sha256']:
        raise ValueError('Different frozen controls.')
    matrix = defaultdict(Counter)
    flags = defaultdict(Counter)
    comparable = Counter()
    for a,b in zip(before['controls'],after['controls'],strict=True):
        if any(a[k]!=b[k] for k in ('kind','group','scene','locations')):
            raise ValueError('Misaligned controls.')
        kind = a['kind']
        matrix[kind][a['outcome']+'_to_'+b['outcome']] += 1
        if 'unscored' not in (a['outcome'],b['outcome']):
            comparable[kind] += 1
        for side, item in (('before',a),('after',b)):
            flags[side].update(item['flags'])
    return dict(matrix=dict(matrix), comparable=dict(comparable), flags=dict(flags),
                kim_before=before['measurement_availability'], kim_after=after['measurement_availability'])

"""Symmetric label transfer using only uniquely located witnesses outside held episodes."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from zipfile import ZipFile

from .fixed_controls import location, samples, evaluate, freeze


def coverage(old, counts, new, totals):
    changes = Counter()
    for key, row in old.items():
        if row['group'] is None or row['excluded']:
            continue
        if key not in new:
            changes['missing'] += 1
        elif counts[key] != 1 or totals[key] != 1:
            changes['ambiguous'] += 1
        elif row['kim'] != new[key]['kim']:
            changes['changed_measurement'] += 1
        elif not new[key]['member']:
            changes['unassigned'] += 1
        elif new[key]['excluded']:
            changes['excluded'] += 1
        else:
            changes['comparable'] += 1
    return dict(changes)


def _read(path):
    with ZipFile(path) as archive:
        goals = json.loads(archive.read('goals.json'))
        by_id, shot_cues = {}, defaultdict(set)
        for r in samples(archive):
            by_id[r['id']] = location(r),r['quality'].get('kim'),r.get('member')
            if r.get('view_shot') is not None:
                shot_cues[r['scene'],r['view_shot']].add((r['scene'],r['cue']))
    counts = Counter(v[0] for v in by_id.values())
    owners = {m['identity']: g['index'] for g in goals['groups']
              for m in g['members'] + g.get('excluded_members', [])}
    return goals, by_id, counts, owners, shot_cues


def _fingerprint(value):
    return sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def exclusions(*paths):
    banks = [_read(path) for path in paths]
    held = set()
    labels = []
    for side, (goals, rows, counts, _, _) in enumerate(banks):
        for label in goals['observation_exclusions']:
            addresses = []
            for oid in label.get('physical_sample') or label['requested']:
                loc, kim, _ = rows.get(oid, (None, None, None))
                addresses.append((loc, kim, counts[loc] if loc else 0))
                if loc:
                    held.add(loc[:2])
            labels.append((side, label['group'], sorted(addresses, key=repr)))
    # Shots are unavailable in older archives. Hold whole contiguous labelled
    # runs plus neighbouring cues on both sides, across both modalities.
    blocked = {(scene, int(cue)+step) for scene, cue in held for step in (-1, 0, 1)}
    complete_shots = []
    for *_, shot_cues in banks:
        covered = set()
        for episode in shot_cues.values():
            if episode & held:
                covered.update(episode & held)
                blocked.update((s,int(c)) for s,c in episode)
        complete_shots.append(len(covered))
    witnesses, tables = [], []
    for goals, rows, counts, owners, _ in banks:
        invalid = {(r['group'], r['scene']) for r in goals.get('scene_exclusions', [])}
        tables.append({loc: (kim, owner) for loc, kim, owner in rows.values() if loc})
        witnesses.append({loc: (kim, owners[owner]) for loc, kim, owner in rows.values()
                          if loc and counts[loc] == 1 and owner in owners and
                          (loc[0], int(loc[1])) not in blocked and (owners[owner], loc[0]) not in invalid})
    votes = [defaultdict(Counter), defaultdict(Counter)]
    for loc, (kim, group) in witnesses[0].items():
        if loc in witnesses[1] and witnesses[1][loc][0] == kim:
            other = witnesses[1][loc][1]
            votes[0][group][other] += 1
            votes[1][other][group] += 1
    from .builder_cohort import _unique

    def key(side, group):
        target = _unique(votes[side][group])
        if target is not None and _unique(votes[1-side][target]) == group:
            return tuple(sorted(((tokens[side], group), (tokens[1-side], target))))
        return ((tokens[side], group),)

    tokens = [_fingerprint(sorted(w.items(), key=repr)) for w in witnesses]
    maps = [defaultdict(set), defaultdict(set)]
    for i, index in enumerate(witnesses):
        for loc, (kim, group) in index.items():
            for j, table in enumerate(tables):
                if loc in table and banks[j][2][loc] == 1 and table[loc][0] == kim and table[loc][1]:
                    maps[j][table[loc][1]].add(key(i, group))

    def status(side, denied, addresses):
        flags = set()
        owners = set()
        for loc, kim, count in addresses:
            if not loc or loc not in tables[side]:
                flags.add('missing')
            elif count != 1 or banks[side][2][loc] != 1:
                flags.add('ambiguous')
            elif tables[side][loc][0] != kim:
                flags.add('changed_measurement')
            elif not (owner := tables[side][loc][1]):
                flags.add('unassigned')
            elif len(maps[side][owner]) != 1:
                flags.add('mixed_owner' if maps[side][owner] else 'unknown_owner')
            else:
                owners.update(maps[side][owner])
        if denied in owners:
            return 'violation'
        if flags:
            return '+'.join(sorted(flags))
        if len(owners) != 1 or len(denied) != 2 or len(next(iter(owners))) != 2:
            return 'unresolved'
        return 'separated'

    # A different owner satisfies a negative label. Only an independently
    # labelled destination can certify that it is the right person.
    positive = defaultdict(set)
    for i,(goals,rows,counts,_,_) in enumerate(banks):
        for label in goals.get('positive_observations',[]):
            for oid in label.get('physical_sample') or label.get('requested',()):
                loc, kim, _ = rows.get(oid,(None,None,None))
                if loc and counts[loc]==1:
                    positive[_fingerprint((loc,kim))].add(key(i,label['group']))
    union = {}
    for side, group, addresses in labels:
        denied = key(side, group)
        token = _fingerprint((denied, addresses))
        item = union.setdefault(token, dict(id=token, origins=[0, 0],
            before=status(0, denied, addresses), after=status(1, denied, addresses)))
        item['origins'][side] += 1
        approved = set().union(*(positive[_fingerprint((loc,kim))] for loc,kim,_ in addresses))
        for index,name in enumerate(('before','after')):
            if item[name]=='separated' and len(approved)==1 and all(
                    maps[index][tables[index][loc][1]]==approved for loc,_,_ in addresses):
                item[name]='verified_destination'
    return dict(controls=[union[k] for k in sorted(union)], labels=len(labels),
                held_cues=len(held),held_shot_coverage=complete_shots,blocked_cues=len(blocked),
                before=dict(Counter(r['before'] for r in union.values())),
                after=dict(Counter(r['after'] for r in union.values())),
                corrected=sum(r['before']=='violation' and r['after']=='verified_destination' for r in union.values()))


def split_gate(before, after, extra=()):
    controls = list(extra)
    for path in (before, after):
        with ZipFile(path) as archive:
            if json.loads(archive.read('goals.json')).get('splits'):
                controls.extend(freeze(path))
    unique = {_fingerprint(sorted(c, key=repr)): c for c in controls}
    frozen = list(unique.values())
    scores = [evaluate(frozen, path)['controls'] for path in (before, after)]
    out = defaultdict(Counter)
    for a, b in zip(*scores):
        scenes = {x[0] for x in a['locations'] if x}
        row = out['within_scene' if len(scenes)==1 else 'cross_scene']
        row['before_'+a['outcome']] += 1
        row['after_'+b['outcome']] += 1
        if b['outcome']=='collision' and a['outcome']!='collision':
            row['new_collisions'] += 1
    return dict(counts=dict(out), passed=bool(unique) and all(
        not r['new_collisions'] and not r['after_unscored'] for r in out.values()))

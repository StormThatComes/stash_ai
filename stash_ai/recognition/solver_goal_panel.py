"""Small training-scene panels for advisory merge and dissolution replays."""
from collections import Counter, defaultdict
from dataclasses import dataclass

from .body_reports import observation_contract
from .database import encoded
from .performer_splits import _assess_split
from .solver_local_screen import score as merge_score


def _sources(db, config):
    yield 'observations', 'members', '', ()
    contract = observation_contract(db, config)
    if contract is not None:
        yield 'body_observations', 'body_members', " AND o.contract=? AND m.status='accepted'", (contract,)


def _members(db, sources, column, values):
    ids = encoded(sorted(values))
    for observations, memberships, extra, args in sources:
        yield from db.execute(f'SELECT o.id,o.scan,m.person FROM {observations} o '
            f'JOIN {memberships} m ON m.observation=o.id WHERE {column} '
            f'IN (SELECT value FROM json_each(?)){extra}', (ids, *args))


@dataclass
class Panel:
    scans: list
    observations: set
    merge_labels: list
    splits: list
    recipients: dict

    def scores(self, predicted):
        results = []
        for labels in self.merge_labels:
            conflicts, joined, assigned = merge_score(labels, predicted)
            fragments = defaultdict(set)
            for oid, label in labels.items():
                if label != -1:
                    fragments[label[1]].add(predicted.get(oid))
            observed = [owners - {None} for owners in fragments.values()]
            common = bool(observed and set.intersection(*observed)) and conflicts == 0
            results.append((common, conflicts, joined, assigned))
        owners = Counter(predicted.values())
        for goal in self.splits:
            row = _assess_split(goal, self.observations, predicted, self.recipients, owners[goal['identity_id']])
            results.append((row['satisfied'], -row['conflicting_samples'] - row['ineligible_samples'], -row['shared_example_pairs'],
                            -row['remaining_source_observations'], -row['withheld_samples']))
        return results


def select(db, config, goals, scans, rivals, baseline_status, maximum=8):
    # Beyond half the selection a second rebuild has little leverage.
    limit = min(maximum, len(scans) // 2)
    if limit < 1:
        return None
    eligible = {s['id'] for s in scans}
    sources = list(_sources(db, config))
    selected, support = set(), []
    for group, result in zip(goals['groups'], baseline_status['groups'], strict=True):
        if not group['members']:
            return None
        missing = set(result.get('missing_scenes', ())) | set(result.get('scene_core_deficits', {}))
        for member in group['members']:
            # Keep one priority per scan regardless of how many VTT cues it holds.
            priorities = {}
            for row in member['observations']:
                scan = row['scan']
                if scan in eligible:
                    priority = (row['scene'] not in missing, row.get('goal_role') != 'reference',
                                scan not in selected, scan)
                    priorities[scan] = min(priority, priorities.get(scan, priority))
            if not priorities:
                return None
            ordered = sorted(priorities, key=priorities.get)
            selected.add(ordered[0])
            if len(selected) > limit:
                return None
            support.extend(ordered)

    split_goals = goals.get('performer_splits', ())
    split_scans = {oid: scan for oid, scan, _ in _members(db, sources, 'm.person',
                   [g['identity_id'] for g in split_goals]) if scan in eligible} if split_goals else {}
    for goal in split_goals:
        examples = goal['examples']
        if any(oid not in split_scans for oid in examples):
            return None
        selected.update(split_scans[oid] for oid in examples)
        locations = list(dict.fromkeys(split_scans[oid] for sample in goal['samples']
                                       for oid in sample if oid in split_scans))
        if not locations:
            return None
        # Include unlabelled source evidence even when both examples share a scene.
        selected.add(next((scan for scan in locations if scan not in selected), locations[0]))
        support.extend(locations)

    if not selected or len(selected) > limit:
        return None
    sources_of_interest = {m['identity_id'] for g in goals['groups'] for m in g['members']}
    sources_of_interest.update(g['identity_id'] for g in split_goals)
    co_present = {p for _, _, p in _members(db, sources, 'o.scan', selected)} - sources_of_interest
    recipients = goals.get('split_existing_performers', {})
    known_recipients = {owner for goal in baseline_status.get('performer_splits', ())
                        for owner in goal['destination_performers']}
    measured = [r['rival'] for r in rivals if r.get('rival') and r['rival'] not in sources_of_interest]
    peers = list(dict.fromkeys(sorted(known_recipients) + measured
                               + sorted(co_present & recipients.keys()) + sorted(co_present)))
    for person in peers[:4]:
        if len(selected) >= limit:
            break
        for observations, memberships, extra, args in sources:
            match = db.execute(f'SELECT MIN(o.scan) FROM {memberships} m JOIN {observations} o '
                f'ON o.id=m.observation WHERE m.person=? AND o.scan IN (SELECT value FROM json_each(?)){extra}',
                (person, encoded(sorted(eligible - selected)), *args)).fetchone()[0]
            if match:
                selected.add(match)
                break
    for scan in support:
        if len(selected) >= limit:
            break
        selected.add(scan)

    local = [s for s in scans if s['id'] in selected]
    observations = {oid for oid, in db.execute('SELECT id FROM observations WHERE scan IN '
                                              '(SELECT value FROM json_each(?))', (encoded(sorted(selected)),))}
    from .body_reports import observations as body_observations
    observations.update(body_observations(db, config, selected))
    historical = {oid: owner for oid, _, owner in _members(db, sources, 'o.scan', selected)}
    labels = []
    alternatives = goals.get('physical_alternatives', {})
    for group in goals['groups']:
        members = {m['identity_id'] for m in group['members']}
        labelled = {oid: -1 for oid, owner in historical.items() if owner not in members}
        for member in group['members']:
            for row in member['observations']:
                if row['scan'] in selected:
                    label = (group['index'], member['identity_id'], row['scan'], row['cue'])
                    for oid in (row['id'], *alternatives.get(row['id'], ())):
                        if oid in observations:
                            labelled[oid] = label
        labels.append(labelled)
    projected = [dict(g, samples=[s for s in g['samples'] if all(oid in observations for oid in s)])
                 for g in split_goals]
    if any(not g['samples'] for g in projected):
        return None
    return Panel(local, observations, labels, projected, recipients)

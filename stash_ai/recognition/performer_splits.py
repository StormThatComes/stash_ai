"""Frozen physical samples for offline mixed-performer split goals."""
from collections import Counter

from .database import encoded
from .identity_report import _select
from .models import namespace


def freeze(db, config, scope, requests, merge_owners):
    from .body_reports import observation_contract
    from .offline_evaluation import _selection

    requested = {}
    for performer, examples in requests:
        _, person = _select(db, namespace(config), None, performer, scope)
        scope = person['scope']
        if person['id'] in merge_owners:
            raise ValueError(f'Performer {performer} is targeted for both merging and splitting.')
        item = requested.setdefault(person['id'], dict(performer_id=performer, examples=set()))
        item['examples'].update(examples)

    _, scans = _selection(db, config, None, scope, allow_partial=True)
    selected = encoded([scan['id'] for scan in scans])
    contract = observation_contract(db, config)
    goals = []
    for identity, request in requested.items():
        performer = request['performer_id']
        faces = {row[0] for row in db.execute('SELECT o.id FROM members m JOIN observations o ON o.id=m.observation '
            'WHERE m.person=? AND o.scan IN (SELECT value FROM json_each(?))', (identity, selected))}
        samples = {face: [face] for face in faces}
        if contract is not None:
            rows = db.execute('SELECT b.id,o.id FROM body_members m JOIN body_observations b '
                'ON b.id=m.observation LEFT JOIN observations o ON o.id=b.face AND o.scan=b.scan AND o.cue=b.cue '
                "WHERE m.person=? AND m.status='accepted' AND b.contract=? "
                'AND b.scan IN (SELECT value FROM json_each(?)) ORDER BY b.id', (identity, contract, selected))
            for body, linked in rows:
                sample = linked if linked in faces else body
                samples.setdefault(sample, []).append(body)
        if len(samples) < 2:
            raise ValueError(f'Split performer {performer} needs at least two current retained samples.')
        examples = sorted(request['examples'])
        if examples:
            by_id = {oid: sample for sample, ids in samples.items() for oid in ids}
            for oid in examples:
                if oid not in by_id:
                    raise ValueError(f'Split example {oid} is not a current member of performer {performer}.')
            if len(examples) < 2 or len({by_id[oid] for oid in examples}) != len(examples):
                raise ValueError(f'Split examples for performer {performer} must identify different physical samples.')
        goals.append(dict(performer_id=performer, identity_id=identity, examples=examples,
                          samples=[samples[k] for k in sorted(samples)]))
    return scope, goals


def addresses(goals):
    return (oid for goal in goals.get('performer_splits', ()) for sample in goal['samples'] for oid in sample)


def assess(goals, status, observations, predicted):
    results = []
    for goal in goals.get('performer_splits', ()):
        counts = Counter()
        examples = dict.fromkeys(goal['examples'])
        unresolved = conflicting = 0
        for sample in goal['samples']:
            owners = {predicted.get(oid) if oid in observations else None for oid in sample}
            if len(owners - {None}) > 1:
                conflicting += 1
            if len(owners) != 1 or None in owners:
                unresolved += 1
                continue
            owner, = owners
            counts[owner] += 1
            for oid in sample:
                if oid in examples:
                    examples[oid] = owner
        required = max(2, len(examples))
        distinct_examples = len(set(examples.values()) - {None})
        satisfied = not unresolved and len(counts) >= required and distinct_examples == len(examples)
        results.append(dict(performer_id=goal['performer_id'], sample_count=len(goal['samples']),
            unresolved_samples=unresolved, conflicting_samples=conflicting, owners=len(counts),
            required_owners=required, resulting_identities=dict(counts),
            example_owners=examples, distinct_examples=distinct_examples,
            satisfied=satisfied))
    if results:
        status['performer_splits'] = results
        passed = all(row['satisfied'] for row in results)
        for key in ('fully_solved', 'admissible', 'strict_fully_solved', 'strict_admissible'):
            if key in status:
                status[key] &= passed


def summary_lines(status):
    for row in status.get('performer_splits', ()):
        state = 'satisfied' if row['satisfied'] else 'unmet'
        yield (f"  Split performer {row['performer_id']}: {state}, {row['owners']} owners, "
               f"{row['sample_count'] - row['unresolved_samples']}/{row['sample_count']} samples assigned"
               + (f", {row['distinct_examples']}/{len(row['example_owners'])} distinct example owners"
                  if row['example_owners'] else ''))


def proposal_pairs(goals):
    """Sample disjoint banks for tighter threshold probes; replay scores all samples."""
    for goal in goals.get('performer_splits', ()):
        samples = goal['samples']
        if goal['examples']:
            labels = set(goal['examples'])
            samples = [sample for sample in samples if any(oid in labels for oid in sample)]
        # Keep projected face/body addresses together. Unlabelled banks only
        # sample within-performer similarities, they never define truth labels.
        size = min(len(samples), 64)
        selected = [samples[i * (len(samples) - 1) // (size - 1)] for i in range(size)]
        yield dict(performer_id=goal['performer_id'],
                   target_observation_ids=[oid for sample in selected[::2] for oid in sample],
                   observation_ids=[oid for sample in selected[1::2] for oid in sample])

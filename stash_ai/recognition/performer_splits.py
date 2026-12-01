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


def _assess_split(goal, observations, predicted, strict):
    counts = Counter()
    examples = dict.fromkeys(goal['examples'])
    example_sample_owners = Counter()
    missing = conflicting = withheld = withheld_examples = 0
    for sample in goal['samples']:
        assignments = {oid: predicted.get(oid) for oid in sample if oid in observations}
        owners = set(assignments.values()) - {None}
        for oid, owner in assignments.items():
            if oid in examples:
                examples[oid] = owner
                withheld_examples += owner is None
                # Withholding a label cannot hide a shared owner on its linked face or body.
                example_sample_owners.update(owners)
        if len(assignments) < len(sample):
            missing += 1
        elif len(owners) > 1:
            conflicting += 1
        else:
            if None in assignments.values():
                withheld += 1
            counts.update(owners)

    unresolved = missing + conflicting + withheld
    shared = sum(n > 1 for n in example_sample_owners.values())
    distinct = len(set(examples.values()) - {None})
    required = max(2, len(examples))
    outcome = 'unmet'
    if not (missing or conflicting or shared or (strict and withheld)):
        if len(counts) >= required and distinct == len(examples):
            outcome = 'satisfied'
        elif distinct and withheld_examples:
            outcome = 'partial'
    return dict(performer_id=goal['performer_id'], sample_count=len(goal['samples']),
                unresolved_samples=unresolved, missing_samples=missing, conflicting_samples=conflicting,
                withheld_samples=withheld, owners=len(counts), required_owners=required,
                resulting_identities=dict(counts), example_owners=examples, distinct_examples=distinct,
                withheld_examples=withheld_examples, shared_example_owners=shared,
                outcome=outcome, satisfied=outcome == 'satisfied')


def assess(goals, status, observations, predicted):
    if not goals.get('performer_splits'):
        return
    strict = goals.get('goal_policy', {}).get('name', 'strict') == 'strict'
    results = [_assess_split(goal, observations, predicted, strict) for goal in goals['performer_splits']]
    status['performer_splits'] = results
    status['admissible'] &= all(row['outcome'] != 'unmet' for row in results)
    status['fully_solved'] &= all(row['satisfied'] for row in results)
    if 'strict_fully_solved' in status:
        complete = all(row['satisfied'] and not row['unresolved_samples'] for row in results)
        status['strict_fully_solved'] &= complete
        status['strict_admissible'] &= complete


def summary_lines(status):
    for row in status.get('performer_splits', ()):
        state = row.get('outcome', 'satisfied' if row['satisfied'] else 'unmet')
        details = [f"{row['owners']} owners",
                   f"{row['sample_count'] - row['unresolved_samples']}/{row['sample_count']} samples fully assigned"]
        if row['example_owners']:
            details.append(f"{row['distinct_examples']}/{len(row['example_owners'])} distinct example owners")
        for key, label in (('withheld_examples', 'withheld examples'), ('shared_example_owners', 'shared example owners'),
                           ('withheld_samples', 'samples with withheld observations'), ('missing_samples', 'missing samples'),
                           ('conflicting_samples', 'conflicting samples')):
            if row.get(key):
                details.append(f"{label}={row[key]}")
        yield f"  Split performer {row['performer_id']}: {state}, " + ', '.join(details)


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

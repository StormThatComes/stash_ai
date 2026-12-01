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
        if not samples:
            raise ValueError(f'Split performer {performer} has no current retained samples.')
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
    # Rebuild binds the final membership IDs to historical identities. Only a
    # binding already associated with a Stash performer can receive a sample.
    existing = {identity: performer for identity, performer in db.execute(
        "SELECT p.id,p.performer FROM people p WHERE p.scope=? AND p.namespace=? AND p.performer<>'' "
        'AND NOT EXISTS (SELECT 1 FROM identity_merges WHERE source=p.id)', (scope, namespace(config)))
        if identity not in requested}
    return scope, goals, existing


def addresses(goals):
    return (oid for goal in goals.get('performer_splits', ()) for sample in goal['samples'] for oid in sample)


def _assess_split(goal, observations, predicted, existing, remaining):
    counts = Counter()
    examples = dict.fromkeys(goal['examples'])
    example_performers = Counter()
    missing = conflicting = withheld = ineligible = withheld_examples = 0
    for sample in goal['samples']:
        assignments = {oid: predicted.get(oid) for oid in sample if oid in observations}
        owners = set(assignments.values()) - {None}
        for oid in assignments.keys() & examples.keys():
            examples[oid] = assignments[oid]
            withheld_examples += assignments[oid] is None
            # Each labelled physical sample gets one vote per destination performer.
            example_performers.update({existing[owner] for owner in owners if owner in existing})
        if len(assignments) < len(sample):
            missing += 1
        elif len(owners) > 1:
            conflicting += 1
        else:
            counts.update(owners)
            if None in assignments.values():
                withheld += 1
            if any(owner not in existing for owner in owners):
                ineligible += 1

    shared = sum(n * (n - 1) // 2 for n in example_performers.values())
    satisfied = not (remaining or missing or conflicting or ineligible or shared)
    return dict(performer_id=goal['performer_id'], sample_count=len(goal['samples']),
                unresolved_samples=missing + conflicting + withheld, missing_samples=missing,
                conflicting_samples=conflicting, withheld_samples=withheld, ineligible_samples=ineligible,
                remaining_source_observations=remaining, owners=len(counts), resulting_identities=dict(counts),
                destination_performers={owner: existing[owner] for owner in counts if owner in existing},
                example_owners=examples, withheld_examples=withheld_examples, shared_example_pairs=shared,
                outcome='satisfied' if satisfied else 'unmet', satisfied=satisfied)


def assess(goals, status, observations, predicted):
    splits = goals.get('performer_splits')
    if not splits:
        return
    sources = {goal['identity_id'] for goal in splits}
    rows = predicted.for_owners(sources) if hasattr(predicted, 'for_owners') else predicted.items()
    remaining = Counter(owner for _, owner in rows if owner in sources)
    results = [_assess_split(goal, observations, predicted, goals['split_existing_performers'],
                             remaining[goal['identity_id']]) for goal in splits]
    status['performer_splits'] = results
    passed = all(row['satisfied'] for row in results)
    for key in ('admissible', 'fully_solved', 'strict_admissible', 'strict_fully_solved'):
        if key in status:
            status[key] &= passed


def summary_lines(status):
    for row in status.get('performer_splits', ()):
        state = row.get('outcome', 'satisfied' if row['satisfied'] else 'unmet')
        details = [f"{row['sample_count'] - row['unresolved_samples']}/{row['sample_count']} samples fully assigned"]
        if 'remaining_source_observations' in row:
            details += [f"source observations={row['remaining_source_observations']}",
                        f"existing destination performers={len(set(row['destination_performers'].values()))}"]
        for key, label in (('ineligible_samples', 'samples with ineligible owners'),
                           ('shared_example_pairs', 'example pairs sharing a performer'), ('withheld_examples', 'withheld examples'),
                           ('withheld_samples', 'samples with withheld observations'), ('missing_samples', 'missing samples'),
                           ('conflicting_samples', 'conflicting samples')):
            if row.get(key):
                details.append(f"{label}={row[key]}")
        yield f"  Split performer {row['performer_id']}: {state}, " + ', '.join(details)


def proposal_pairs(goals):
    """Sample disjoint banks for tighter threshold probes; replay scores all samples."""
    for goal in goals.get('performer_splits', ()):
        samples = goal['samples']
        if len(samples) < 2:
            continue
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

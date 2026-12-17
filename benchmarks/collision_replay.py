"""One disputed auxiliary body at a time. Never amend the source or relax a veto."""
import json

from stash_ai.recognition.fragmentation_records import obs, person, code


def select(archive, observation):
    candidates = []
    for line in archive.open('pairs.jsonl'):
        pair = json.loads(line)
        proof = pair.get('body_global') or {}
        examples = proof.get('same_cue_examples') or []
        if (proof.get('blockers') != ['person_copresence'] or proof.get('component_blockers')
                or len(examples) != 1 or observation not in examples[0]['bodies']):
            continue
        candidates.append((pair['people'], examples[0]))
    if len(candidates) != 1:
        raise ValueError('Select a single-cue body collision with no other blockers.')
    people, cue = candidates[0]
    records = {}
    for line in archive.open('observations.jsonl'):
        row = json.loads(line)
        if (row['id'] in cue['bodies'] and row['kind'] == 'body'
                and row.get('contract_matches_current', True) and row['cue'] == cue['cue']
                and row['scene'] == cue['scene']):
            records[row['id']] = row
    if (len(records) != 2 or {r['member'] for r in records.values()} != set(people)
            or (records[observation].get('decision') or {}).get('role') != 'auxiliary'):
        raise ValueError('The disputed observation must be an assigned auxiliary body.')
    return {oid: row['member'] for oid, row in records.items()}


def independent_votes(db, oid, owners, config):
    """Compare both claims to disjoint, same-scan anchor banks without the disputed cue."""
    from stash_ai.recognition.body_identity import Scores, independent, vector
    from stash_ai.recognition.body_numeric import pixel
    from stash_ai.recognition.body_observations import contract
    settings = config.data['sapiensid']['identities']
    query = dict(db.execute('SELECT id,scan,cue,seconds,embedding,quality FROM body_observations '
                            'WHERE id=? AND rejected IS NULL', (oid,)).fetchone())
    query['_vector'] = vector(query)
    scores = Scores(config)
    result = []
    for owner in owners:
        rows = db.execute("""SELECT b.id,b.scan,b.cue,b.seconds,b.embedding,b.quality
            FROM body_observations b JOIN body_members m ON m.observation=b.id
            WHERE b.scan=? AND b.contract=? AND b.cue<>? AND m.person=?
              AND b.embedding IS NOT NULL AND b.rejected IS NULL AND m.role='anchor'
              AND m.status='accepted' AND json_extract(m.proof,'$.view_exclusion') IS NULL
            ORDER BY b.cue,b.id LIMIT 129""", (query['scan'], contract(config), query['cue'], owner)).fetchall()
        entry = dict(owner=person(owner))
        result.append(entry)
        if len(rows) > 128:
            entry['status'] = 'budget'
            continue
        bank = independent([dict(r) for r in rows if not pixel(query) or pixel(r) != pixel(query)], settings)
        entry['support'] = len(bank)
        if len(bank) < settings['attach_min_support']:
            entry['status'] = 'insufficient_support'
            continue
        for row in bank:
            row['_vector'] = vector(row)
        mean, minimum = scores.compare_query(query, bank)
        entry.update(status='measured', mean=mean, minimum=minimum)
    return result


def validate(db, members, expected, observation, config):
    from stash_ai.recognition.body_global import report
    from stash_ai.recognition.view_diagnostics import overlap_examples
    owners, evidence = [], []
    for oid, owner in expected.items():
        row = db.execute("SELECT m.person,m.role,m.proof,s.scope,s.namespace FROM body_members m "
                         "JOIN body_observations b ON b.id=m.observation JOIN scans s ON s.id=b.scan "
                         "WHERE m.observation=? AND m.status='accepted'", (members[oid]['id'],)).fetchone()
        if (not row or person(row['person']) != owner
                or (oid == observation and row['role'] != 'auxiliary')):
            raise ValueError('Control assignment changed. Refresh the report.')
        owners.append(row['person'])
        evidence.append(dict(observation=oid, owner=owner, role=code(row['role']),
                             reason=code(json.loads(row['proof']).get('reason'))))
    overlaps = overlap_examples(db, owners)
    if len(overlaps) != 1 or set(overlaps[0]['bodies']) != set(expected):
        raise ValueError('The control is no longer a single collision.')
    result = report(db, config, row['scope'], row['namespace'], focus=owners)
    if not any(set(p['people']) == set(owners) and p['blockers'] == ['person_copresence']
               for p in result['pairs']):
        raise ValueError('The control no longer has the same isolated veto.')
    for entry in evidence:
        entry['outside_cue'] = independent_votes(db, members[entry['observation']]['id'], owners, config)
    return evidence


def omit_auxiliary(db, oid):
    # Only called with the private variant copy. Do not remove the linked face,
    # its peer, or the physical cue. A seed-only exclusion would leave the
    # disputed attachment eligible to veto again.
    with db:
        updated = db.execute("UPDATE body_observations SET rejected='inspection_omission' "
                             "WHERE id=? AND rejected IS NULL", (oid,))
        if updated.rowcount != 1:
            raise ValueError('Disputed observation unavailable.')


def outcome(expected, omitted, rows):
    peer, = set(expected) - {omitted}
    if rows[omitted]['owner'] is not None:
        raise ValueError('Disputed observation survived the omission.')
    return dict(peer=peer, peer_owner=rows[peer]['owner'],
                peer_unchanged=rows[peer]['owner'] == expected[peer],
                status='review_required', veto_retained=True)

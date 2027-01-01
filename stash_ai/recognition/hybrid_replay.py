"""Reopen fully covered local hybrid sources for cold policy migrations."""
import json

from .database import encoded


def _witnesses(proof, people):
    """Check all direct edges. Never discard an inherited veto or an unknown core."""
    pairs, witnesses, bodies = set(), set(), set()
    for pair in proof.get('proofs', ()):
        edge = frozenset((pair['left'], pair['right']))
        if (len(edge) != 2 or not edge <= people or edge in pairs or pair.get('blockers') != []
                or pair.get('cooccurring') is not False):
            return None
        pairs.add(edge)
        for key in ('guard_observations', 'guard_person_observations', 'guard_face_missing',
                    'missing_original_cores', 'recovered_vetoes'):
            if any(pair.get(key, ())):
                return None
        for key in ('observations', 'person_observations', 'body_witness_observations'):
            sides = pair.get(key)
            if not isinstance(sides, list) or len(sides) != 2:
                return None
            for ids in sides:
                if not isinstance(ids, list) or not ids or not all(isinstance(i, str) for i in ids):
                    return None
                witnesses.update(ids)
                if key != 'observations':
                    bodies.update(ids)
    if len(pairs) == len(people)*(len(people)-1)//2:
        return witnesses, bodies


def _covered(db, target, raw, selected, scope, namespace, policy, contract):
    from .body_identity import available
    from .reference_roles import latest_candidate_rowid
    from .scan_heads import predicate

    proof = json.loads(raw)
    if (proof.get('route') != 'sapiensid_hybrid' or proof.get('outcome') != 'merge'
            or proof.get('frozen') is not True or proof.get('blockers') != []
            or not proof.get('policy') or proof['policy'] == policy
            or proof.get('contract') != contract or proof.get('scan') not in selected):
        return False
    people = set(proof['original_cores'])
    if len(people) < 2 or target not in people or people != set(proof['people']):
        return False
    evidence = _witnesses(proof, people)
    if not evidence:
        return False
    witnesses, bodies = evidence
    owners = encoded(sorted(people))
    # A component has one canonical root. No chains, other routes, confirmed
    # publications or additional children may be detached along with it.
    sources = set()
    for source, root, local, same in db.execute("""
        SELECT source,target,status='local',evidence=? FROM identity_merges
        WHERE source IN (SELECT value FROM json_each(?))
           OR target IN (SELECT value FROM json_each(?))""", (raw,owners,owners)):
        if root != target or not local or not same:
            return False
        sources.add(source)
    if sources != people - {target}:
        return False
    if db.execute("""SELECT count(*) FROM people WHERE scope=? AND namespace=?
            AND id IN (SELECT value FROM json_each(?))""",(scope,namespace,owners)).fetchone()[0] != len(people):
        return False
    queries = [
        'SELECT DISTINCT c.scan FROM candidates c WHERE c.person IN (SELECT value FROM json_each(?))',
        'SELECT DISTINCT o.scan FROM members m JOIN observations o ON o.id=m.observation '
        'WHERE m.person IN (SELECT value FROM json_each(?))']
    if available(db):
        queries.append('SELECT DISTINCT b.scan FROM body_members m JOIN body_observations b '
                       'ON b.id=m.observation WHERE m.person IN (SELECT value FROM json_each(?))')
    if any(scan not in selected for sql in queries for scan, in db.execute(sql, (owners,))):
        return False
    # Old local ownership may be rebound only when every original is present
    # and every original profile has retained provenance in the replay.
    ids = encoded(sorted(witnesses))
    count = db.execute(f"""SELECT count(*) FROM observations o JOIN scans s ON o.scan=s.id
          JOIN members m ON m.observation=o.id JOIN candidates c ON c.rowid={latest_candidate_rowid('o.id')}
          WHERE o.id IN (SELECT value FROM json_each(?)) AND s.scope=? AND s.namespace=?
          AND s.status='complete' AND {predicate()} AND o.rejected IS NULL AND o.embedding IS NOT NULL
          AND m.person=? AND c.scan=o.scan AND c.status='accepted' AND c.person=m.person AND c.policy=?""",
          (ids,scope,namespace,target,proof['policy'])).fetchone()[0]
    if count != len(witnesses):
        return False
    from .shared_person_evidence import expression
    ready = db.execute(f"""SELECT count(*) FROM person_evidence e
        WHERE e.observation IN (SELECT value FROM json_each(?)) AND e.contract=?
        AND e.status='ready' AND length({expression('embedding')})=16384""",
        (encoded(sorted(bodies)),contract)).fetchone()[0]
    if ready != len(bodies):
        return False
    origins = {p for p, in db.execute("""SELECT DISTINCT person FROM identity_origins
        WHERE person IN (SELECT value FROM json_each(?)) AND observation IN (SELECT value FROM json_each(?))""",
        (owners,ids))}
    return origins == people


def reopen(db, selected, config, scope, namespace):
    """Caller owns the rebuild transaction. A failed replay restores every alias."""
    from .clustering import matching_policy
    from .person_signal import available, contract
    if not config.data['sapiensid']['enabled'] or not available(db):
        return
    if not db.execute('SELECT 1 FROM identity_merges LIMIT 1').fetchone():
        return
    policy, expected = matching_policy(config), contract(config)
    scans = {item['scan'] for item in selected}
    limit = config.data['sapiensid']['execution']['plan_bytes']//8
    # Finish the cursor before editing the same table. Fetch one proof at a
    # time even for a long history of large multi-source decisions.
    roots = [r[0] for r in db.execute("""SELECT DISTINCT m.target FROM identity_merges m
        JOIN people p ON p.id=m.target WHERE p.scope=? AND p.namespace=? AND m.status='local'
        AND m.target IN (SELECT f.person FROM members f JOIN observations o ON o.id=f.observation
            WHERE o.scan IN (SELECT value FROM json_each(?)))
        AND NOT EXISTS (SELECT 1 FROM identity_merges z WHERE z.source=m.target)""", (scope,namespace,encoded(sorted(scans))))]
    for root in roots:
        row = db.execute("""SELECT evidence FROM identity_merges WHERE target=? AND status='local'
            AND length(CAST(evidence AS BLOB))<=? LIMIT 1""", (root,limit)).fetchone()
        if not row:
            continue
        try:
            covered = _covered(db,root,row[0],scans,scope,namespace,policy,expected)
        except (ValueError, TypeError, KeyError, AttributeError):
            # Incomplete legacy evidence is not permission to remove a guard.
            continue
        if covered:
            db.execute("DELETE FROM identity_merges WHERE target=? AND status='local'", (root,))

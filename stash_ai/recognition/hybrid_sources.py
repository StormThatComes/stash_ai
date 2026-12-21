"""Original-core provenance and read-only mode coverage diagnostics."""
from itertools import islice

from . import body_observations
from .person_signal import contract
from .scan_heads import predicate


def original_body(db, config, face, owner):
    """Use a unique, current completed cue as veto evidence only.

    Caller has checked face authority. Never replace an unavailable or
    incompatible person projection or a corrected association.
    """
    from .body_identity import available
    if not available(db) or not body_observations.available(db):
        return None
    if db.execute('SELECT 1 FROM person_evidence WHERE observation=? LIMIT 1', (face,)).fetchone():
        return None
    rows = db.execute("SELECT b.embedding,b.rejected,m.person,m.status,"
        "json_extract(m.proof,'$.contact_correction.original_face') AS corrected "
        "FROM body_observations b JOIN observations o ON b.face=o.id AND b.scan=o.scan AND b.cue=o.cue "
        "JOIN body_cues c ON c.scan=b.scan AND c.contract=b.contract AND c.cue=b.cue "
        "JOIN scans s ON s.id=b.scan LEFT JOIN body_members m ON m.observation=b.id "
        "WHERE b.face=? AND b.contract=? AND s.status='complete' "
        "AND json_extract(m.proof,'$.reason') IS NOT 'contact_face_attachment' AND "+predicate()+" LIMIT 2",
        (face, body_observations.contract(config))).fetchall()
    if len(rows)!=1:
        return None
    row = rows[0]
    if (row['corrected'] or row['person']!=owner or row['status']!='accepted'
            or row['rejected'] is not None or not row['embedding']):
        return None
    return row['embedding']


def equivalent(db, identifier, owner, scope, namespace, expected, admission):
    """Resolve an inactive original only through a unique identical physical sample."""
    return resolve(db, identifier, owner, scope, namespace, expected, admission)[0]


def _source(db, identifier, owner, actual):
    """Describe the face decision independently from membership and strict authority."""
    from .fragmentation_records import obs, person, code
    from .reference_roles import latest_candidate_rowid
    from .identity_merges import canonical

    row = db.execute(f"""SELECT s.scene,o.cue,o.rejected,c.status,
            CASE WHEN json_valid(c.payload) THEN json_extract(c.payload,'$.reason') END AS reason
        FROM observations o JOIN scans s ON s.id=o.scan LEFT JOIN candidates c
          ON c.rowid={latest_candidate_rowid('o.id')} AND c.scan=o.scan
        WHERE o.id=?""", (identifier,)).fetchone()
    relation = 'same_owner'
    if actual is None:
        relation = 'unassigned'
    elif actual != owner:
        try:
            relation = ('historical_alias' if canonical(db, actual) == canonical(db, owner)
                        else 'different_owner')
        except ValueError:
            relation = 'alias_cycle'
    return dict(observation=obs(identifier), scene=row['scene'], cue=row['cue'],
                current_owner=person(actual), owner_relation=relation,
                face_status='rejected' if row['rejected'] is not None else
                code(row['status']) or ('member' if actual else 'unassigned'),
                face_reason=code(row['rejected'] or row['reason']))


def resolve(db, identifier, owner, scope, namespace, expected, admission, *, diagnostic=None):
    """Report the first failed condition without broadening the production query."""
    from .reference_roles import strict_sql
    from .shared_person_evidence import expression
    rows = db.execute(f"""SELECT o.id,o.scan,o.cue,o.seconds,o.geometry,o.quality,o.dimensions,o.embedding,
            e.status AS person_status,{expression('embedding')} AS person_embedding,e.metadata AS person_metadata,
            m.person, {strict_sql()} AS authority, o.rejected, ({admission}) AS admitted
        FROM observations old JOIN scans prior ON prior.id=old.scan
        LEFT JOIN members original ON original.observation=old.id
        JOIN scans s ON s.scene=prior.scene AND s.scope=prior.scope AND s.namespace=prior.namespace
            AND s.input_sha=prior.input_sha AND s.id<>prior.id
        JOIN observations o ON o.scan=s.id AND o.cue=old.cue AND o.seconds=old.seconds
            AND o.source=old.source AND o.rect=old.rect AND o.geometry=old.geometry
            AND o.dimensions=old.dimensions AND o.embedding=old.embedding
        LEFT JOIN members m ON m.observation=o.id
        LEFT JOIN person_evidence e ON e.observation=o.id AND e.contract=?
        WHERE old.id=? AND (original.person IS NULL OR original.person=?) AND old.rejected IS NULL
          AND prior.scope=? AND prior.namespace=? AND prior.status='complete'
          AND s.status='complete' AND {predicate()} LIMIT 2""",
        (expected, identifier, owner, scope, namespace)).fetchall()
    if not rows:
        return None, 'no_exact_match'
    if len(rows) != 1:
        return None, 'ambiguous_match'
    row = rows[0]
    # Diagnostics may explain the mismatch but cannot authorize a substitute.
    if diagnostic is not None:
        diagnostic.update(_source(db, row['id'], owner, row['person']))
        diagnostic['strict'] = bool(row['authority'])
        if row['person'] and row['person'] != owner:
            from .final_body_pass import checked_root
            try:
                current = checked_root(db,row['person'],scope,namespace)
                original = checked_root(db,owner,scope,namespace)
                diagnostic['verified_alias'] = bool(current and current == original)
            except ValueError:
                diagnostic['verified_alias'] = False
    mismatch = diagnostic['owner_relation'] if diagnostic else 'different_owner'
    failure = (mismatch if row['person'] != owner else
               'face_rejected' if row['rejected'] is not None else
               'not_strict' if not row['authority'] else
               'not_admitted' if not row['admitted'] else
               'embedding_missing' if not row['embedding'] else None)
    return (None, failure) if failure else (row, 'matched')


def alias_guard(db, identifier, owner, scope, namespace, expected):
    """An exact active original can veto through a verified alias, never train."""
    from .final_body_pass import checked_root
    from .shared_person_evidence import expression
    row = db.execute(f'''SELECT o.id,o.dimensions,o.embedding,m.person,
             e.status AS person_status,{expression('embedding')} AS person_embedding
        FROM observations o JOIN scans s ON s.id=o.scan JOIN members m ON m.observation=o.id
        LEFT JOIN person_evidence e ON e.observation=o.id AND e.contract=?
        WHERE o.id=? AND o.rejected IS NULL AND o.embedding IS NOT NULL AND m.person<>?
        AND s.scope=? AND s.namespace=? AND s.status='complete' AND {predicate()}''',
        (expected, identifier, owner, scope, namespace)).fetchone()
    if row and checked_root(db, row['person'], scope, namespace) == owner:
        return row


def _mismatch(db, identifier, owner):
    # Compare one current cue in SQLite. Never return pixels, embeddings or paths.
    checks = [('original_owner', '(m.person IS NULL OR m.person=?)'),
              ('original_rejected', 'old.rejected IS NULL'),
              ('original_incomplete', "prior.status='complete'"),
              ('no_active_replacement', 's.id IS NOT NULL AND s.id<>prior.id'),
              ('active_incomplete', "s.status='complete'"),
              ('input_changed', 's.input_sha=prior.input_sha'),
              ('cue_missing', 'o.id IS NOT NULL')]
    checks.extend((field+'_changed', f'o.{field}=old.{field}')
                  for field in ('seconds', 'source', 'rect', 'geometry', 'dimensions', 'embedding'))
    # Longest matching prefix across candidates. A single candidate must pass
    # every condition, even if several detections share a cue.
    cases = ' '.join(f'WHEN NOT COALESCE(({expr}),0) THEN {i}'
                     for i, (_, expr) in enumerate(checks))
    depth = db.execute(f"""SELECT max(CASE {cases} ELSE {len(checks)} END)
        FROM observations old JOIN scans prior ON prior.id=old.scan
        LEFT JOIN members m ON m.observation=old.id
        LEFT JOIN scans s ON s.scene=prior.scene AND s.scope=prior.scope
            AND s.namespace=prior.namespace AND {predicate()}
        LEFT JOIN observations o ON o.scan=s.id AND o.cue=old.cue
        WHERE old.id=?""", (owner, identifier)).fetchone()[0]
    return checks[depth][0] if depth is not None and depth < len(checks) else 'no_exact_match'


def replacement(db, config, identifier, owner, scope, namespace, expected, *, diagnostic=None):
    from .clustering import reference_admission
    from .reference_compatibility import fallback_sql
    from .scanning import scan_identity
    admission = reference_admission(config.data['clustering'], scan_policy=scan_identity(config, namespace),
                                    compatibility=fallback_sql(db, config, namespace))
    row, reason = resolve(db, identifier, owner, scope, namespace, expected, admission, diagnostic=diagnostic)
    if reason == 'no_exact_match':
        return _mismatch(db, identifier, owner)
    if row is not None:
        if row['person_status'] != 'ready' or row['person_embedding'] is None:
            return 'matched_projection_unavailable'
    return reason


def gap(db, expected, owner, identifier):
    row = db.execute("SELECT s.scene,s.status,m.person,o.rejected,e.status AS projection,"
        "EXISTS(SELECT 1 FROM person_evidence x WHERE x.observation=o.id) AS other,"+predicate()+" AS active "
        "FROM observations o JOIN scans s ON o.scan=s.id LEFT JOIN members m ON m.observation=o.id "
        "LEFT JOIN person_evidence e ON e.observation=o.id AND e.contract=? WHERE o.id=?",
        (expected, identifier)).fetchone()
    if row is None:
        return dict(reason='missing_observation', scene=None)
    source = _source(db, identifier, owner, row['person'])
    reason = ('inactive_scan' if not row['active'] or row['status']!='complete' else
              source['owner_relation'] if row['person']!=owner else 'face_rejected' if row['rejected'] else
              'contract_mismatch' if not row['projection'] and row['other'] else
              'projection_missing' if not row['projection'] else
              'projection_unavailable' if row['projection']!='ready' else 'reference_admission')
    return dict(source, reason=reason,
                owner_changed=row['person'] is not None and row['person'] != owner,
                active=bool(row['active'] and row['status']=='complete'))


def modes(rows, settings):
    from .hybrid_references import body_vector
    from .independent_evidence import Votes
    import numpy as np
    clusters = []
    for row in rows:
        v = body_vector(row)
        compatible = [c for c in clusters if all(float(v @ w)>=settings['person_threshold'] for w in c[0])]
        if len(compatible)!=1:
            clusters.append(([], Votes(), set()))
            cluster = clusters[-1]
        else:
            cluster = compatible[0]
        cluster[0].append(v)
        cluster[1].add(row)
        cluster[2].add(row['scene'])
    return [(np.asarray(values),dict(scenes=sorted(scenes), support=len(votes), samples=len(values),
              supported=len(votes)>=settings['min_support'])) for values,votes,scenes in clusters]


def mode_review(left, right, settings):
    from .hybrid_evidence import scores
    result = []
    for bank, other in ((left,right),(right,left)):
        details = []
        for values, record in bank:
            best = max(((scores(values,v)['minimum'], i) for i,(v,r) in enumerate(other) if r['supported']),
                       default=None)
            state = ('unknown' if best is None else 'contradictory' if best[0]<settings['person_threshold']
                     else 'supported' if record['supported'] else 'rare_compatible')
            details.append(dict(record, best_minimum=best[0] if best else None,
                                peer=best[1] if best else None, state=state))
        result.append(details)
    return result


def review(db, config, scope, namespace, result, focus):
    from .fragmentation_records import obs, person
    from .hybrid_references import _rows
    from .inspection_runtime import check_cancelled
    settings = config.data['sapiensid']['matching']
    expected = contract(config)
    gaps, restored, profiles, comparisons, scenes = {}, {}, {}, [], set()
    budget = min(512, config.data['sapiensid']['execution']['reference_bytes']//131072)
    gaps_truncated = modes_truncated = False
    for p in result['pairs']:
        owners = (p['left'],p['right'])
        if not focus.keys() & set(owners):
            continue
        check_cancelled()
        for owner, missing, recovered in zip(owners,p.get('missing_original_cores',[[],[]]),
                                              p.get('recovered_vetoes',[[],[]])):
            for i in recovered:
                restored[obs(i)] = person(owner)
            for i in missing:
                if len(gaps)>=512:
                    gaps_truncated=True
                    break
                if obs(i) in gaps:
                    continue
                record = gap(db,expected,owner,i)
                if record['reason'] == 'inactive_scan':
                    details = {}
                    record['replacement'] = replacement(db, config, i, owner, scope, namespace,
                                                        expected, diagnostic=details)
                    if details:
                        record['active_candidate'] = details
                active = record.get('active_candidate', {})
                if active.get('verified_alias'):
                    state = 'verified_alias_veto_only'
                elif active.get('owner_relation') in ('historical_alias','alias_cycle','different_owner'):
                    state = 'owner_changed_or_unverified'
                elif active.get('strict') is False:
                    state = 'lost_strict'
                else:
                    state = record.get('replacement',record['reason'])
                gaps[obs(i)] = dict(record, owner=person(owner), provenance=state, positive_support=False)
                if record['scene'] is not None:
                    scenes.add(record['scene'])
        if not {'unsupported_body_mode','incomplete_body_mode_coverage'}.intersection(p['blockers']):
            continue
        if len(comparisons)>=64:
            modes_truncated=True
            continue
        for owner in owners:
            if owner in profiles:
                continue
            limit = min(budget,64)
            rows = list(islice(_rows(db,config,scope,namespace,[owner]),limit+1))
            if len(rows)>limit:
                modes_truncated=True
                profiles[owner]=None
            else:
                profiles[owner]=modes(rows,settings)
                budget -= len(rows)
        if all(profiles[o] is not None for o in owners):
            comparisons.append(dict(people=list(map(person,owners)),
                modes=mode_review(*(profiles[o] for o in owners),settings)))
    from collections import Counter
    causes = Counter(g.get('replacement', g['reason']) for g in gaps.values())
    return dict(gap_causes=dict(causes), gaps=gaps, recovered_vetoes=restored, affected_scenes=sorted(scenes,key=int),
                mode_checks=comparisons, gap_examples_truncated=gaps_truncated,
                mode_checks_truncated=modes_truncated, truncated=gaps_truncated or modes_truncated)

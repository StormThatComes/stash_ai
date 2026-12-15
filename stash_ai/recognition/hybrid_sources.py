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
    if len(rows) == 1:
        row = rows[0]
        if (row['person']==owner and row['authority'] and row['admitted']
                and row['rejected'] is None and row['embedding']):
            return row


def gap(db, expected, owner, identifier):
    row = db.execute("SELECT s.scene,s.status,m.person,o.rejected,e.status AS projection,"
        "EXISTS(SELECT 1 FROM person_evidence x WHERE x.observation=o.id) AS other,"+predicate()+" AS active "
        "FROM observations o JOIN scans s ON o.scan=s.id LEFT JOIN members m ON m.observation=o.id "
        "LEFT JOIN person_evidence e ON e.observation=o.id AND e.contract=? WHERE o.id=?",
        (expected, identifier)).fetchone()
    if row is None:
        return dict(reason='missing_observation', scene=None)
    reason = ('inactive_scan' if not row['active'] or row['status']!='complete' else
              'different_owner' if row['person']!=owner else 'face_rejected' if row['rejected'] else
              'contract_mismatch' if not row['projection'] and row['other'] else
              'projection_missing' if not row['projection'] else
              'projection_unavailable' if row['projection']!='ready' else 'reference_admission')
    from .fragmentation_records import person
    return dict(reason=reason, scene=row['scene'], current_owner=person(row['person']),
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
    truncated = False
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
                    truncated=True
                    break
                record = gap(db,expected,owner,i)
                gaps[obs(i)] = dict(record, owner=person(owner))
                if record['scene'] is not None:
                    scenes.add(record['scene'])
        if not {'unsupported_body_mode','incomplete_body_mode_coverage'}.intersection(p['blockers']):
            continue
        if len(comparisons)>=64:
            truncated=True
            continue
        for owner in owners:
            if owner in profiles:
                continue
            limit = min(budget,64)
            rows = list(islice(_rows(db,config,scope,namespace,[owner]),limit+1))
            if len(rows)>limit:
                truncated=True
                profiles[owner]=None
            else:
                profiles[owner]=modes(rows,settings)
                budget -= len(rows)
        if all(profiles[o] is not None for o in owners):
            comparisons.append(dict(people=list(map(person,owners)),
                modes=mode_review(*(profiles[o] for o in owners),settings)))
    return dict(gaps=gaps, recovered_vetoes=restored, affected_scenes=sorted(scenes,key=int),
                mode_checks=comparisons, truncated=truncated)

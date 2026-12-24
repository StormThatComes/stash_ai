"""Facial veto evidence attached to body identities and their historical aliases."""
from itertools import groupby
from operator import itemgetter

from .database import encoded
from .memory_size import size
from .pose_policy import anchor_sql
from .reference_roles import strict_sql
from .resource_errors import ResourceLimit
from .scan_heads import predicate as current_scan


# A correction disavows this body-to-face link. The original pointer stays on the
# detector row for inspection, and a subsequent different pointer is separate evidence.
def _corrected(face):
    return f"COALESCE(json_extract(m.proof,'$.contact_correction.original_face')={face},0)"


# An untyped witness, or one without a surviving correction, cannot be disproven.
# Read the history in SQLite so long chains of aliases do not materialize all their
# per-body source addresses (or another serialized copy) in Python.
_HISTORICAL = f"""
    WITH links(proof,owner,face,body) AS MATERIALIZED (
        SELECT p.id,owner.key,face.key,body.value FROM proofs p
        JOIN json_each(p.evidence,'$.face_witness_body_links') owner
        JOIN json_each(owner.value) face JOIN json_each(face.value) body
    )
    SELECT f.value AS face,links.body FROM proofs p
    JOIN json_each(p.evidence,'$.face_witnesses') owner JOIN json_each(owner.value) f
    LEFT JOIN links ON links.proof=p.id AND links.owner=owner.key AND links.face=f.value
    LEFT JOIN body_members m ON m.observation=links.body WHERE NOT {_corrected('f.value')}
"""
# json_tree also visits the nested arrays of early endpoint proofs. A missing
# membership cannot disprove a face on an original, retained body observation.
_CORE_POINTERS = f"""
    SELECT b.face AS face,b.id AS body FROM proofs p JOIN json_tree(p.evidence,'$.cores') core
    JOIN body_observations b ON b.id=core.atom LEFT JOIN body_members m ON m.observation=b.id
    WHERE json_type(p.evidence,'$.face_witness_body_links') IS NULL AND core.type='text'
    AND b.face IS NOT NULL AND NOT {_corrected('b.face')}
"""


def check_plan(required, limit):
    if required > limit:
        raise ResourceLimit('Global body plan exceeds sapiensid.execution.plan_bytes for facial veto provenance.',
                            budget='sapiensid.execution.plan_bytes', limit=limit, requested=required)


def inherited(db, evidence, *, include_cores):
    """Recover historical vetoes, including implicit raw links in older body promotions."""
    query = 'WITH proofs(id,evidence) AS (SELECT 1,?) SELECT face FROM (' + _HISTORICAL + ')'
    if include_cores:
        query += ' UNION SELECT face FROM (' + _CORE_POINTERS + ')'
    for row in db.execute(query, (evidence,)):
        yield row[0]


def current(db, person, grouping, alias_sources, plan_limit, history_bytes):
    """Yield each face and, only for link-only witnesses, its surviving body sources."""
    query = f"""
        WITH proofs(id,evidence) AS (
            SELECT min(source),evidence FROM identity_merges WHERE source IN (SELECT value FROM json_each(?))
            AND json_extract(evidence,'$.route') IN ('body_global','body_scene') GROUP BY evidence
        ), history(face,body) AS MATERIALIZED (
            {_HISTORICAL} UNION {_CORE_POINTERS}
        ), sources(face,body) AS (
            SELECT face,body FROM history
            UNION SELECT o.id,NULL FROM observations o JOIN members m ON m.observation=o.id
            JOIN scans s ON s.id=o.scan WHERE m.person=? AND o.rejected IS NULL
            AND {strict_sql()} AND {anchor_sql('o', grouping)} AND {current_scan()}
            UNION SELECT b.face,b.id FROM body_members m JOIN body_observations b ON b.id=m.observation
            JOIN scans s ON s.id=b.scan JOIN observations o ON o.id=b.face
            WHERE m.person=? AND b.rejected IS NULL AND o.rejected IS NULL
            AND json_extract(m.proof,'$.reason') IS NOT 'contact_face_attachment'
            AND NOT (m.role='auxiliary' AND json_extract(m.proof,'$.reference_scope') IS 'none')
            AND NOT {_corrected('b.face')} AND {current_scan()}
        )
        SELECT face,body,o.dimensions,s.id AS active, face IN (SELECT face FROM history) AS inherited,
               (edge.role='anchor' AND edge.status='accepted' AND
                json_extract(edge.proof,'$.reference_scope')='scene') AS scene_anchor
        FROM sources LEFT JOIN body_members edge ON edge.observation=sources.body
        LEFT JOIN observations o ON o.id=face AND o.rejected IS NULL
        LEFT JOIN scans s ON s.id=o.scan AND {current_scan()} ORDER BY face,body
    """
    rows = db.execute(query, (alias_sources, person, person))
    for face, sources in groupby(rows, key=itemgetter('face')):
        first = next(sources)
        if first['active'] is None:
            yield None
            continue
        witness = dict(id=face, dimensions=first['dimensions'])
        if first['inherited']:
            witness['inherited'] = True
        # NULL sorts first. An independent source makes all body pointers redundant.
        if first['body'] is not None:
            links = [first['body']]
            working = history_bytes + size(witness) + size(links) + len(encoded(links))
            check_plan(working, plan_limit)
            for row in sources:
                body = row['body']
                working += size(body) + len(encoded(body)) + 16
                check_plan(working, plan_limit)
                links.append(body)
            witness['body_links'] = links
            if len(links) == 1 and not first['inherited'] and first['scene_anchor']:
                witness['scene_anchor_link'] = True
                check_plan(working + 128, plan_limit)
        yield witness


def proof_fields(bank, people, plan_limit, working):
    """Record the exact body observations behind every exclusively link-based veto."""
    witnesses = {}
    links = {}
    for person in people:
        faces = []
        body_links = {}
        for row in bank[person]['faces']:
            # Pages are streamed; account for the retained Python containers plus
            # their JSON representation before adding more rows to the decision.
            working += size(row) + len(encoded(row)) + 32
            check_plan(working, plan_limit)
            faces.append(row['id'])
            if row.get('body_links'):
                body_links[row['id']] = row['body_links']
        witnesses[person] = faces
        if body_links:
            links[person] = body_links
    fields = dict(face_witnesses=witnesses)
    if links:
        fields['face_witness_body_links'] = links
    return fields


def scene_fields(person, rows, plan_limit, working):
    """Freeze implicit scene-promotion pointers at the time the alias is created."""
    links = {}
    for row in rows:
        face = row['face']
        if face is None or face == row['corrected_face']:
            continue
        if face not in links:
            working += 192 + size(face) + len(encoded(face))
            links[face] = []
        body = row['id']
        working += 16 + size(body) + len(encoded(body))
        check_plan(working, plan_limit)
        links[face].append(body)
    for bodies in links.values():
        bodies.sort()
    return dict(face_witnesses={person: sorted(links)},
                face_witness_body_links={person: links} if links else {})

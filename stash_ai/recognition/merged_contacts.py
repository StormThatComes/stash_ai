"""Revisit temporal vetoes after committed identity reconciliation, without new votes."""
from collections import defaultdict
from functools import lru_cache
import json

from .body_attempts import transition
from .body_reads import recoverable
from .contact_face_evidence import ownership_conflict, VERSION
from .database import encoded
from .identity_merges import canonical
from .masked_face_claims import reservations
from .merged_rivals import view_bindings


def conflicts(proof, face, cue):
    check = proof.get('contact_confirmation', {})
    local = check.get('same_frame', {})
    temporal = check.get('temporal', {})
    source = temporal.get('original_owner')
    if (not source or not local.get('confirmed') or local.get('face') != face
            or local.get('version') != VERSION or ownership_conflict(local)
            or check.get('competing_body') is not None or proof.get('view_exclusion')
            or proof.get('query_only_reason') or proof.get('contact_correction')
            or temporal.get('reason') != 'temporal_identity_conflict'):
        return
    for stage in (local, local.get('upper_body', {})):
        if stage.get('competing_face') or any(p.get('competing_head') or p.get('landmark_contact')
                                            for p in stage.get('peers', ())):
            return
    peers = []
    for n in temporal.get('neighbours', ()):
        if not n.get('credible_rival'):
            continue
        rival = n.get('rival_owner')
        if (not rival or rival == source or n.get('cue') not in (cue-1, cue+1)
                or not n.get('rival_observation') or not n.get('rival_face')):
            return
        peers.append((rival, n['cue'], n['rival_observation'], n['rival_face']))
    if peers:
        return source, peers


def recheck(db, selected, config):
    from .body_identity import policy
    from .body_observations import contract
    current, stamp = contract(config), policy(config)
    root = lru_cache(maxsize=4096)(lambda person: canonical(db, person))
    @lru_cache(maxsize=4096)
    def committed(person):
        target = root(person)
        while person != target:
            person, status = db.execute('SELECT target,status FROM identity_merges WHERE source=?',
                                        (person,)).fetchone()
            if status == 'pending':
                return None
        return target

    from .connected_attachment import resolve
    resolve(db, selected, config, current, stamp)
    for item in recoverable(db, selected, {'unconfirmed_contact_face'}):
        scan = item['scan']
        pending = []
        wanted = set()
        claims = defaultdict(int)
        for oid, cue, face, person, payload in db.execute("""
            SELECT b.id,b.cue,b.face,m.person,d.proof FROM body_observations b
            JOIN body_members d ON d.observation=b.id
            JOIN observations o ON o.id=b.face AND o.cue=b.cue AND o.scan=b.scan
            JOIN members m ON m.observation=o.id
            WHERE b.scan=? AND b.contract=? AND d.policy=? AND b.rejected IS NULL
              AND b.embedding IS NOT NULL AND o.rejected IS NULL AND d.status='withheld'
              AND d.person IS NULL AND json_extract(d.proof,'$.reason')='unconfirmed_contact_face'
              AND NOT coalesce(json_extract(b.quality,'$.quality.query_only'),0)
            """, (scan, current, stamp)):
            owner = root(person)
            claims[cue, owner] += 1
            if committed(person) is None:
                continue
            if evidence := conflicts(json.loads(payload), face, cue):
                source, peers = evidence
                pending.append((oid, cue, owner, source, peers))
                wanted.update([source, *(r[0] for r in peers)])
        if not pending:
            continue
        # A committed alias or an applied, unambiguous final view redirect is
        # required in addition to the live face memberships on both sides.
        targets = {p[2] for p in pending}
        bindings = view_bindings(db, targets, {s for s in wanted if root(s) not in targets})
        def resolved(source):
            return bindings.get(source, committed(source))
        occupied = {(cue, root(person)) for cue, person in db.execute(
            'SELECT b.cue,d.person FROM body_observations b JOIN body_members d ON d.observation=b.id '
            'WHERE b.scan=? AND b.contract=? AND d.person IS NOT NULL', (scan, current))}
        occupied.update((cue, owner) for cue, owner, _ in reservations(db, scan, current))
        for oid, cue, owner, source, peers in pending:
            if (claims[cue, owner] != 1 or (cue, owner) in occupied or resolved(source) != owner
                    or any(resolved(rival) != owner for rival, *_ in peers)):
                continue
            # Reuse only independently assigned faces. No body attachment can
            # become a temporal witness, even when both sides were withheld.
            for _, other, body, face in peers:
                row = db.execute("""
                    SELECT m.person FROM body_observations b
                    JOIN observations o ON o.id=b.face AND o.cue=b.cue AND o.scan=b.scan
                    JOIN members m ON m.observation=o.id JOIN body_members d ON d.observation=b.id
                    WHERE b.scan=? AND b.contract=? AND b.cue=? AND b.id=? AND b.face=?
                      AND b.rejected IS NULL AND o.rejected IS NULL AND d.policy=?
                      AND json_extract(d.proof,'$.view_exclusion') IS NULL
                      AND NOT coalesce(json_extract(b.quality,'$.quality.query_only'),0)
                    """, (scan, current, other, body, face, stamp)).fetchone()
                if not row or committed(row[0]) != owner:
                    break
            else:
                proof = json.loads(db.execute('SELECT proof FROM body_members WHERE observation=?',
                                              (oid,)).fetchone()[0])
                transition(proof, status='accepted', person=owner, role='auxiliary', reference_scope='none',
                           reason='contact_face_attachment', claim_review='resolved_temporal_rival')
                proof.pop('track_blocker', None)
                check = proof['contact_confirmation']
                check['attachment'] = 'resolved_temporal_rival'
                if 'attachment_review' in check:
                    check['prior_attachment_review'] = check['attachment_review']
                check['attachment_review'] = dict(eligible=True, reason='resolved_temporal_rival')
                db.execute("UPDATE body_members SET status='accepted',role='auxiliary',person=?,proof=? "
                           "WHERE observation=? AND status='withheld' AND person IS NULL",
                           (owner, encoded(proof), oid))

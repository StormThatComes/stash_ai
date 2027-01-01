"""Resolve only collisions caused by unverified auxiliary body assignments."""
import json

from .body_attempts import transition
from .database import encoded
from .inspection_runtime import check_cancelled


_INFERRED = {'fragment_body_attachment', 'frozen_face_body_bank', 'joint_body_claim', 'local_body_track'}


def eligible(pair, config):
    from .scene_consensus import local_match
    from .strict_cohorts import strong, threshold
    face = config.data['recognition']
    match = max(face['match_threshold'], config.data['clustering']['cohesion_threshold'])
    if strong(pair, config) and pair.mean >= match and pair.peak >= 2 * match:
        return True
    # A single local collision can also dispute a small fragment, provided
    # both original face banks have independent support in the same scan.
    return (local_match(pair, config) and pair.mean >= threshold(config)
            and pair.peak >= match + 2 * face['ambiguity_margin']
            and any(min(counts) >= 3 and max(counts) >= 8 for _,counts in pair.local))


def withdrawals(db, people, pair, config):
    """Return a complete immutable plan or veto. No changes during nomination."""
    from .body_identity import policy
    if not eligible(pair, config):
        return
    stamp = policy(config)
    # Include every body sharing a cue with the other owner's face or body.
    # A measured association or an anchor must never be treated as expendable.
    sql = """
        SELECT b.scan,b.cue,b.id,m.role,m.policy,json_extract(m.proof,'$.reason'),
               json_extract(m.proof,'$.contact_correction'),f.person,
               EXISTS(SELECT 1 FROM observations o JOIN members fm ON fm.observation=o.id
                      WHERE o.scan=b.scan AND o.cue=b.cue AND o.rejected IS NULL AND fm.person=?)
        FROM body_members m JOIN body_observations b ON b.id=m.observation
        LEFT JOIN members f ON f.observation=b.face
        WHERE m.person=? AND m.status='accepted' AND (
            EXISTS(SELECT 1 FROM observations o JOIN members fm ON fm.observation=o.id
                   WHERE o.scan=b.scan AND o.cue=b.cue AND o.rejected IS NULL AND fm.person=?)
            OR EXISTS(SELECT 1 FROM body_observations p JOIN body_members pm ON pm.observation=p.id
                      WHERE p.scan=b.scan AND p.cue=b.cue AND p.id<>b.id
                      AND pm.person=? AND pm.status='accepted'))
    """
    remove, protected = {}, set()
    for owner, other in (people,people[::-1]):
        for scan,cue,oid,role,version,reason,corrected,linked,occupied in db.execute(
                sql,(other,owner,other,other)):
            check_cancelled()
            if version != stamp or corrected is not None:
                return
            if (role != 'auxiliary' or reason not in _INFERRED or linked is not None):
                # A sole measured face can explain its own body, but never a
                # second face or a second independently supported body.
                if (occupied or (scan,cue) in protected or linked != owner
                        or reason != 'measured_face_association'):
                    return
                protected.add((scan,cue))
            else:
                remove[oid] = owner
            if len(remove) + len(protected) > 128:
                return
    if not remove:
        return
    # A two-witness fragment also needs a shared scan.
    if min(pair.support) < 3 and not pair.local:
        return
    return sorted(remove.items())


def apply(db, consensus, target):
    """Only invoked after the full frozen component passes the ordinary alias checks."""
    remove = {oid: owner for link in consensus['links'] for oid, owner in link.get('withdrawals', ())}
    for oid, owner in sorted(remove.items()):
        check_cancelled()
        row = db.execute("SELECT proof FROM body_members WHERE observation=? AND person=? "
                         "AND role='auxiliary' AND status='accepted'", (oid, owner)).fetchone()
        if row is None:
            raise ValueError('Body ownership changed during strict consensus.')
        proof = json.loads(row[0])
        if proof.get('reason') not in _INFERRED:
            raise ValueError('Body assignment changed during strict consensus.')
        proof.update(person=owner, status='accepted', role='auxiliary')
        transition(proof, person=None, status='withheld', reason='consensus_body_conflict',
                   consensus_owner=target)
        for field in ('retry_when','rooted_track','rooted_view','fragment_support'):
            proof.pop(field, None)
        db.execute("UPDATE body_members SET person=NULL,status='withheld',proof=? WHERE observation=?",
                   (encoded(proof), oid))

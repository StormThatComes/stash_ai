"""A missing pose head may be bridged only by an independently verified owner."""
import json

from .body_attempts import transition
from .body_reads import recoverable
from .database import encoded
from .mask_connectivity import overlap, _points
from .models import checked_detection
from .reference_roles import latest_candidate_rowid, STRICT_REASONS


def supported(proof, owner, settings):
    attempts = proof.get('previous_attempts') or ()
    if (proof.get('claim_review') != 'unlinked_face_missing_head' or not attempts
            or proof.get('view_exclusion') or proof.get('contested_by') or proof.get('contact_correction')):
        return False
    last = attempts[-1]
    if (last.get('reason') != 'frozen_face_body_bank' or last.get('person') != owner
            or last.get('query_owner',owner) != owner or last.get('failed_checks')
            or last.get('independent_support',0) < max(4,settings['identities']['attach_min_support'])):
        return False
    score, low, rival = (last.get(k) for k in ('score','minimum','runner'))
    return (all(type(v) in (float,int) for v in (score,low,rival))
            and low >= max(.1,settings['matching']['person_threshold'])
            and score >= max(.25,settings['identities']['match_threshold'])
            and score-rival >= max(.1,settings['identities']['ambiguity_margin']))


def _bracket(db,scan,cue,owner,contract,stamp):
    # A previous attachment is never an endpoint. Check all assigned faces,
    # even when another person has no measured body in a neighbouring cue.
    before, after, anchor = False, False, False
    for row in db.execute("""
        SELECT o.cue,m.person,d.role,d.person AS linked FROM observations o
        JOIN members m ON m.observation=o.id
        LEFT JOIN body_observations b ON b.face=o.id AND b.scan=o.scan AND b.cue=o.cue
             AND b.seconds=o.seconds AND b.contract=? AND b.rejected IS NULL
        LEFT JOIN body_members d ON d.observation=b.id AND d.status='accepted' AND d.policy=?
             AND json_extract(d.proof,'$.reason')='measured_face_association'
             AND json_extract(d.proof,'$.contact_correction') IS NULL
        WHERE o.scan=? AND o.cue BETWEEN ? AND ? AND o.cue<>? AND o.rejected IS NULL
        """,(contract,stamp,scan,cue-2,cue+2,cue)):
        if row['person'] != owner:
            return False
        if row['linked'] == owner:
            before |= row['cue'] < cue
            after |= row['cue'] > cue
            anchor |= row['role'] == 'anchor'
    return before and after and anchor


def resolve(db,selected,config,contract,stamp):
    from .clustering import matching_policy
    from .inspection_runtime import check_cancelled
    if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='body_quality_masks'").fetchone():
        return
    policy = matching_policy(config)
    for item in recoverable(db,selected,{'body_copresence_conflict'}):
        scan = item['scan']
        rows = db.execute(f"""
            SELECT b.id,b.cue,b.geometry,d.proof,o.geometry AS detection,o.id AS fid,m.person,
                   json_extract(c.payload,'$.reason') AS route
            FROM body_observations b JOIN body_members d ON d.observation=b.id
            JOIN observations o ON o.scan=b.scan AND o.cue=b.cue AND o.seconds=b.seconds
            JOIN members m ON m.observation=o.id
            JOIN candidates c ON c.rowid={latest_candidate_rowid('o.id')}
            WHERE b.scan=? AND b.contract=? AND b.rejected IS NULL AND b.face IS NULL
              AND d.policy=? AND d.person IS NULL AND d.status='withheld'
              AND json_extract(d.proof,'$.reason')='body_copresence_conflict'
              AND json_extract(d.proof,'$.claim_review')='unlinked_face_missing_head'
              AND json_extract(b.quality,'$.quality.detected_people')=1
              AND json_extract(b.quality,'$.quality.box_overlap')=0
              AND NOT coalesce(json_extract(b.quality,'$.quality.query_only'),0)
              AND o.rejected IS NULL AND c.status='accepted' AND c.person=m.person AND c.policy=? AND c.scan=o.scan
              AND NOT EXISTS (SELECT 1 FROM identity_merges WHERE source=m.person)
              AND NOT EXISTS (SELECT 1 FROM observations t WHERE t.scan=b.scan AND t.cue=b.cue AND t.id<>o.id)
              AND NOT EXISTS (SELECT 1 FROM body_observations t WHERE t.scan=b.scan AND t.cue=b.cue AND t.id<>b.id)
            """,(scan,contract,stamp,policy))
        for row in rows:
            check_cancelled()
            proof, owner = json.loads(row['proof']), row['person']
            if (row['route'] not in STRICT_REASONS or not supported(proof,owner,config.data['sapiensid'])
                    or not _bracket(db,scan,row['cue'],owner,contract,stamp)):
                continue
            try:
                face = checked_detection(json.loads(row['detection']))
                pose = json.loads(row['geometry'])
                points = _points(pose) if isinstance(pose,dict) else None
                if not points or len(points)<5 or set(points).intersection((0,1,2)):
                    continue
                mask = db.execute('SELECT mask FROM body_quality_masks WHERE observation=?',(row['id'],)).fetchone()
                if not mask:
                    continue
                measured = overlap(mask[0],pose,face)
            except (TypeError,ValueError,IndexError,OverflowError):
                continue
            if (measured.get('face_fraction',0)<.95 or measured.get('landmarks_same')!=5
                    or measured.get('shoulders_same')!=2 or measured.get('joints_same')!=len(points)):
                continue
            transition(proof, status='accepted', person=owner, role='auxiliary', reference_scope='none',
                       reason='contact_face_attachment', claim_review='bracketed_mask_continuity')
            proof.pop('track_blocker',None)
            proof['connected_face'] = dict(face=row['fid'], **measured)
            db.execute("UPDATE body_members SET status='accepted',role='auxiliary',person=?,proof=? "
                       "WHERE observation=? AND status='withheld' AND person IS NULL",
                       (owner,encoded(proof),row['id']))

"""Recheck one unsupported face pointer without changing stored witnesses."""
import json
import numpy as np

from .independent_evidence import unit
from .isolated_face_veto import Support
from .reference_roles import latest_candidate_rowid
from .inspection_runtime import check_cancelled


def provenance(db, record, owner):
    # Current() has already distinguished direct strict references from links.
    # An inherited reference (including a raw legacy pointer) is permanent.
    if record.get('inherited'):
        return 'historical'
    if not record.get('body_links'):
        return 'strict'
    if len(record['body_links']) != 1:
        return 'linked'
    row = db.execute(f"""
        SELECT o.scan, o.cue, m.person, c.status, json_extract(c.payload,'$.reason') AS reason,
               bm.person AS linked, bm.status AS body_status, bm.role, json_extract(bm.proof,'$.reason') AS path
        FROM observations o LEFT JOIN members m ON m.observation=o.id
        LEFT JOIN candidates c ON c.rowid={latest_candidate_rowid('o.id')} AND c.scan=o.scan AND c.person IS NULL
        JOIN body_observations b ON b.face=o.id AND b.scan=o.scan AND b.cue=o.cue
        JOIN body_members bm ON b.id=bm.observation WHERE o.id=? AND b.id=?""",
        (record['id'], record['body_links'][0])).fetchone()
    if (row and row['person'] is None and row['status']=='withheld' and
            row['reason']=='auxiliary_insufficient_support' and row['linked']==owner and
            row['body_status']=='accepted' and row['role']=='auxiliary' and row['path']=='local_body_track'):
        return 'unsupported_track_link'
    return 'linked'


def _details(db, rec, owner):
    raw = db.execute('SELECT scan,cue,seconds,quality FROM observations WHERE id=?',(rec['id'],)).fetchone()
    q = json.loads(raw['quality'])
    shot = q.get('view_shot', (q.get('quality') or {}).get('view_shot'))
    return (provenance(db, rec, owner), raw['scan'], shot,
            (('cue',raw['scan'],raw['cue']),('time',raw['scan'],raw['seconds']),('crop',unit(raw))))


def adjudicate(pair, bank, cfg, evidence):
    """Only one endpoint can explain ALL violations, across both sides."""
    if pair['blockers'] != ['face_contradiction'] or not hasattr(evidence,'db'):
        return
    a, b = pair['people']
    faces = [bank[p]['faces'] for p in (a,b)]
    count = len(faces[0])*len(faces[1])
    if (not count or count>100_000 or max(map(len,faces))>1024 or
            min(map(len,faces))<2 or any(bank[p].get('provisional') for p in (a,b))):
        return
    if not any(r.get('body_links') and not r.get('inherited') for side in faces for r in side):
        return
    # Decline the optional recheck rather than exceed the configured budget.
    if count + sum(evidence.stats[k] for k in ('body_witness_comparisons','face_witness_comparisons')) > evidence.limit:
        return
    sides = [[(r,_details(evidence.db,r,p)) for r in side] for p,side in zip((a,b),faces)]
    if not any(m[0]=='unsupported_track_link' for side in sides for r,m in side):
        return
    evidence.charge(count, 'face')
    floor = cfg.data['sapiensid']['matching']['face_floor']
    threshold = cfg.data['recognition']['match_threshold']
    weak = None
    violations = 0
    strong = []
    for left, x in sides[0]:
        check_cancelled()
        v = evidence.feature(left, 'face')
        for right, y in sides[1]:
            score = float(np.dot(v, evidence.feature(right,'face')))
            if score < floor:
                violations += 1
                endpoints = [(r['id'],m) for r,m in ((left,x),(right,y)) if m[0]=='unsupported_track_link']
                if len(endpoints)!=1 or (weak and endpoints[0]!=weak):
                    return
                weak = endpoints[0]
            elif score >= threshold and x[0]==y[0]=='strict' and len(strong)<256:
                strong.append((score, left['id'], x, right['id'], y))
    if not weak:
        return
    _, (_, scan, shot, _) = weak
    def other_view(meta):
        return meta[1]!=scan or (shot is not None and meta[2] is not None and meta[2]!=shot)
    support = Support(threshold)
    for score, first, x, second, y in strong:
        if other_view(x) and other_view(y):
            support.add(score, (dict(id=first,origin='strict'),x[3]),(dict(id=second,origin='strict'),y[3]))
    pair['link_review'] = dict(origin='unsupported_track_link', violations=violations,
                               independent_matches=len(support.pairs), confirmed=len(support.pairs)>=2)
    if len(support.pairs)>=2:
        pair['face_evidence'] = 'corroborated_without_weak_link'
        pair['blockers'].remove('face_contradiction')

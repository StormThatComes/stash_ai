"""Recheck one unsupported face pointer without changing stored witnesses."""
import json
import numpy as np

from .independent_evidence import unit
from collections import defaultdict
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
    # At most 100,000 bits plus one short integer per left witness.
    # Do not let same-shot hits consume slots before the weak view is known.
    strong = [0] * len(sides[0])
    # Stream right-side blocks. Repeated full-bank LRU scans can evict
    # every right vector before the following left witness gets to it.
    right_side = sides[1]
    capacity = getattr(evidence, 'cache_bytes', 0)
    stride = max(1, min(len(right_side), capacity//(2*(512+4*max(
        (r.get('dimensions') or 512 for r,_ in right_side))))))
    if not hasattr(evidence,'cache_bytes'):
        stride = len(right_side)
    for start in range(0,len(right_side),stride):
        check_cancelled()
        block = right_side[start:start+stride]
        vectors = [evidence.feature(r,'face') for r,_ in block]
        for i, (left, x) in enumerate(sides[0]):
            check_cancelled()
            v = evidence.feature(left, 'face')
            for j, ((right, y), vector) in enumerate(zip(block,vectors),start):
                score = float(np.dot(v, vector))
                if not np.isfinite(score):
                    return
                if score < floor:
                    violations += 1
                    endpoints = [(r['id'],m) for r,m in ((left,x),(right,y)) if m[0]=='unsupported_track_link']
                    if len(endpoints)!=1 or (weak and endpoints[0]!=weak):
                        return
                    weak = endpoints[0]
                elif score >= threshold and x[0]==y[0]=='strict':
                    strong[i] |= 1 << j
    if not weak:
        return
    _, (_, scan, shot, _) = weak
    def other_view(meta):
        return meta[1]!=scan or (shot is not None and meta[2] is not None and meta[2]!=shot)
    tags = [[m[3] if other_view(m) else () for _,m in side] for side in sides]
    count = independent_pair_count(strong, *tags)
    pair['link_review'] = dict(origin='unsupported_track_link', violations=violations,
                               independent_matches=count, confirmed=count>=2)
    if count>=2:
        pair['face_evidence'] = 'corroborated_without_weak_link'
        pair['blockers'].remove('face_contradiction')


def independent_pair_count(edges, left, right):
    """Exact certificate up to two, including shared crops across different owners."""
    indices = defaultdict(int)
    valid = 0
    for j, stamps in enumerate(right):
        if stamps and len(set(stamps)) == len(stamps):
            valid |= 1 << j
            for key in stamps:
                indices[key] |= 1 << j

    def conflicts(keys):
        bits = 0
        for key in keys:
            bits |= indices.get(key, 0)
        return bits

    union = 0
    for hits in edges:
        union |= hits & valid
        if union.bit_count() >= 2:
            break
    if not union:
        return 0
    if union.bit_count() == 1:
        return int(any(hits & union and keys and len(set(keys))==len(keys)
                       and not (conflicts(keys) & union) for hits,keys in zip(edges,left)))
    blocked = [conflicts(keys) for keys in right]
    previous = []
    for hits, stamps in zip(edges, left):
        keys = frozenset(stamps)
        if not keys or len(keys) != len(stamps):
            continue
        overlap = conflicts(keys)
        available = hits & valid & ~overlap
        if not available:
            continue
        for other, excluded, choices in previous:
            if not keys.isdisjoint(other):
                continue
            first, second = available & ~excluded, choices & ~overlap
            if first.bit_count() > second.bit_count():
                first, second = second, first
            while first and second:
                bit = first & -first
                if second & ~blocked[bit.bit_length()-1]:
                    return 2
                first ^= bit
        previous.append((keys, overlap, available))
    return int(bool(previous))

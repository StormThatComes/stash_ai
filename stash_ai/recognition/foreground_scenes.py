"""One-generation attachments between verified short foreground scenes."""
from collections import Counter
from itertools import combinations
import json

from .body_guards import FaceGuard
from .body_identity import Scores, _prepare_vectors, policy
from .body_observations import contract
from .database import encoded
from .foreground_identity import accept, active
from .foreground_motion import align
from .scan_heads import predicate


# The original union held at most 32 recent and 32 selected scans.
MAX_SHORTLIST = 64


def candidates(db, selected, window):
    """Bound the extra recovery pass independently of library size.

    Look at recent short scans and small explicit selections. Normal global
    matching handles the full library. Never substitute an obsolete scan.
    """
    if not selected:
        return []
    chosen = {item['scan'] for item in selected}
    ids = list(chosen) if len(chosen) <= MAX_SHORTLIST else []
    if len(ids) > 32:
        # Count a scan in both sets once. Never displace a recent rival or
        # choose an arbitrary prefix of an oversized explicit selection.
        recent = {r[0] for r in db.execute('SELECT id FROM scans ORDER BY rowid DESC LIMIT 32')}
        if len(recent | chosen) > MAX_SHORTLIST:
            ids = []
    # Do not let the current import consume the history slots as well.
    # Skipping at most len(ids) rows still visits at most MAX_SHORTLIST rows.
    history = min(32, MAX_SHORTLIST - len(ids))
    sql = """WITH chosen(id) AS (SELECT value FROM json_each(?)), shortlist(id) AS (
        SELECT id FROM (SELECT id FROM scans WHERE id NOT IN (SELECT id FROM chosen)
                        ORDER BY rowid DESC LIMIT ?)
        UNION ALL SELECT id FROM chosen)
        SELECT s.id,s.scope,s.namespace,s.scene,s.total,s.policy_sha,
        CASE WHEN json_valid(s.manifest) THEN json_extract(s.manifest,'$.cues[0][0]') END AS clock_origin
        FROM shortlist l JOIN scans s ON s.id=l.id
        JOIN scans first ON first.id=?
        WHERE s.scope=first.scope AND s.namespace=first.namespace AND s.policy_sha=first.policy_sha
        AND s.status='complete' AND s.total=s.cursor AND s.total BETWEEN 1 AND ? AND """ + predicate()
    records = [dict(r, selected=r['id'] in chosen) for r in db.execute(sql, (
        encoded(ids), history, selected[0]['scan'], min(32, window)))]
    if not any(r['selected'] for r in records):
        return []
    return sorted(records, key=lambda r: (r['selected'], r['scene']))


def cost(rows):
    """Count retained bodies, paired face inputs and serialized decisions."""
    return sum(3 * (len(r['embedding']) + len(r['face_embedding'] or b'')) + 8192
               + sum(len((r[key] or '').encode()) for key in
                     ('quality', 'geometry', 'linked_geometry', 'face_quality'))
               + len(encoded(r['proof']).encode()) for r in rows)


def snapshot(db, scan, stamp, expected, *, subjects=False, grouping=None):
    """Load retained, non-rejected evidence only. Check the entire frame on use."""
    query = """SELECT b.id,b.cue,b.scan,b.seconds,b.face,b.quality,b.geometry,b.embedding,
        m.person,m.proof,m.status,m.role,f.geometry AS linked_geometry,
        f.dimensions AS face_dimensions,f.embedding AS face_embedding,f.quality AS face_quality,
        f.rejected AS face_rejected,fm.person AS face_person
        FROM body_observations b JOIN body_members m ON m.observation=b.id
        LEFT JOIN observations f ON f.id=b.face LEFT JOIN members fm ON fm.observation=b.face
        WHERE b.scan=? AND b.contract=? AND m.policy=? AND b.rejected IS NULL AND b.embedding IS NOT NULL"""
    if subjects:
        query += """ AND m.status='accepted' AND m.role='auxiliary'
            AND json_extract(m.proof,'$.reason')='distinct_visible_subject'"""
    limit = 12 if subjects else 64
    rows = [dict(r) for r in db.execute(query + ' ORDER BY b.cue,b.id LIMIT ?', (
        scan['id'], expected, stamp, limit + 1))]
    if len(rows) > limit:
        return []
    if grouping is not None:
        from .pose_policy import anchor_sql
        from .reference_roles import strict_sql
        strict = """SELECT 1 FROM observations f JOIN members fm ON fm.observation=f.id
            WHERE f.id=? AND f.scan=? AND f.cue=? AND f.rejected IS NULL AND f.embedding IS NOT NULL AND """
        strict += strict_sql('f', 'fm') + ' AND ' + anchor_sql('f', grouping)
    from .frame_controls import BodyTiles
    tiles = BodyTiles(db)
    for row in rows:
        tiles.mark(row)
        row['proof'] = json.loads(row['proof'])
        if (grouping is not None and row['face_person'] and row['status'] == 'withheld'
                and row['proof'].get('reason') == 'unconfirmed_contact_face'):
            row['face_anchor'] = bool(db.execute(strict, (row['face'], row['scan'], row['cue'])).fetchone())
    _prepare_vectors(rows)
    return rows


def writable(db, person, scan):
    """Never reparent a face, an alias, a published performer or another scan."""
    return bool(db.execute("""SELECT 1 FROM people p WHERE p.id=? AND p.performer IS NULL
        AND NOT EXISTS (SELECT 1 FROM members WHERE person=p.id)
        AND NOT EXISTS (SELECT 1 FROM identity_merges WHERE source=p.id OR target=p.id)
        AND NOT EXISTS (SELECT 1 FROM body_members m JOIN body_observations b ON b.id=m.observation
                        WHERE m.person=p.id AND b.scan<>?)""", (person, scan)).fetchone())


def attach(db, source, pairs, config, stamp):
    """Apply the whole correspondence atomically inside the rebuild transaction."""
    from .assignment_delta import enqueue
    targets = {a['person']: (b, metrics) for a, b, metrics in pairs}
    if not all(writable(db, owner, source['id']) for owner in targets):
        return
    updates = []
    for r in db.execute("""SELECT m.* FROM body_observations b JOIN body_members m ON m.observation=b.id
                          WHERE b.scan=? AND m.person IS NOT NULL""", (source['id'],)):
        d = json.loads(r['proof'])
        if (r['person'] not in targets or r['policy'] != stamp or r['role'] != 'auxiliary'
                or d.get('reason') not in ('distinct_visible_subject', 'cohort_motion', 'cohort_reappearance')):
            return
        other, metrics = targets[r['person']]
        accept(d, other['person'], 'cohort_continuation', mask_continuation=dict(
            metrics, adjacent=other['id'], witness_ids=[b['id'] for _, b, _ in pairs]))
        updates.append((other['person'], encoded(d), r['observation']))
    db.executemany("UPDATE body_members SET person=?,proof=? WHERE observation=?", updates)
    enqueue(db, source['scope'], source['namespace'], dict(scan=source['id'], scene=source['scene']),
            config, True, 'cohort_continuation')


def complete(rows):
    if not rows or len({r['cue'] for r in rows}) != 1 or len({r['person'] for r in rows}) != len(rows):
        return False
    return all(r['person'] and not r['face_person'] and
               r['proof'].get('mask_cohort', {}).get('subjects') == len(rows) for r in rows)


def reconcile(db, selected, config, *, history=None):
    from .replay_intervention import omitted
    data = config.data['sapiensid']
    settings = data['identities']
    match = data['global_matching']
    if not match['enabled'] or not active(settings) or omitted('global_body_merge') or match['min_support'] > 2:
        return
    scans = candidates(db, selected, settings['contact_max_cues'])
    if not scans:
        return
    stamp, expected = policy(config), contract(config)
    scores = Scores(config)
    guard = FaceGuard(db, config, scores=scores)
    def score(a, b):
        return float(scores.compare_query(a, [b])[0])
    def allows(a, b):
        return guard.allows(a, [b]) and guard.allows(b, [a])
    limits = dict(settings, **{k: max(settings[k], match[k]) for k in (
        'match_threshold', 'cohesion_threshold', 'ambiguity_margin')})
    frames = []
    remaining = data['execution']['reference_bytes']
    for scan in reversed(scans):
        if not scan['selected'] and not frames:
            break
        rows = snapshot(db, scan, stamp, expected, subjects=True)
        if complete(rows):
            remaining -= cost(rows)
            if remaining < 0:
                return
            frames.append((scan, rows))
    proposals = []
    budget = data['execution']['plan_bytes']
    available = data['execution']['max_candidate_pairs']
    for (old, first), (new, second) in combinations(reversed(frames), 2):
        if not new['selected']:
            continue
        pairs = align(second, first, limits, score, allows)
        if pairs:
            budget -= sum(2048 + len(encoded(p).encode()) for _, _, p in pairs)
            available -= len(pairs)
            if budget < 0 or available < 0:
                return  # A prefix cannot establish uniqueness.
            proposals.append((new, old, pairs))
    incidents = Counter(scan['id'] for new, old, _ in proposals for scan in (new, old))
    for new, old, pairs in proposals:
        if incidents[new['id']] == incidents[old['id']] == 1:
            attach(db, new, pairs, config, stamp)
    from .foreground_fragments import recover
    recover(db, scans, config, stamp, expected, limits, scores, guard, remaining, budget, available,
            history=history, selected=selected)

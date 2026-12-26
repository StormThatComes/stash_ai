"""Preserve a frozen anonymous core's name when a new strict face bank proves it."""
from collections import Counter
import json

from .body_identity import Scores, enabled, policy, quality, vector
from .body_observations import contract
from .contact_face_evidence import retained
from .foreground_identity import active, evidence
from .foreground_scenes import candidates, writable
from .reference_roles import observation_sql


def _links(replay, mapping):
    for item in replay.execute("SELECT * FROM pool_promotions WHERE mode='known_view' LIMIT 33"):
        proof = json.loads(item['proof'])
        group = proof.get('source_owner')
        ids = set(json.loads(item['selected_ids']))
        if (group not in mapping or proof.get('external_reference') or
                (proof.get('view') or {}).get('authority') != 'strict' or not 2 <= len(ids) <= 12):
            continue
        claims = replay.execute("SELECT observation FROM pool_claims WHERE source=? LIMIT 2",
                                (item['source'],)).fetchall()
        if len(claims) != 1 or proof.get('query_ids') != [claims[0][0]]:
            continue
        # The whole final group must be covered by this proof, including after auxiliary recovery.
        final = mapping[group]
        if any(key not in (final, group) and value == final for key, value in mapping.items()):
            continue
        members = replay.execute('SELECT observation FROM members WHERE person IN (?,?) LIMIT 13', (group, final))
        if ids == {r[0] for r in members}:
            yield group, claims[0][0], ids


def _rows(db, scans, expected, budget):
    rows = []
    for scan in scans:
        args = scan['id'], expected
        if db.execute('SELECT COUNT(*) FROM body_cues WHERE scan=? AND contract=?', args).fetchone()[0] != scan['total']:
            continue
        for row in db.execute("""SELECT b.id,b.scan,b.cue,b.seconds,b.embedding,b.quality,b.geometry,b.face,
                    m.person,m.proof,m.status,m.role,m.policy,fm.person AS face_person,
                    f.rejected AS face_rejected, f.embedding IS NOT NULL AND f.rejected IS NULL AS valid_face
                FROM body_observations b LEFT JOIN body_members m ON m.observation=b.id
                LEFT JOIN observations f ON f.id=b.face AND f.scan=b.scan AND f.cue=b.cue
                LEFT JOIN members fm ON fm.observation=b.face
                WHERE b.scan=? AND b.contract=? AND b.rejected IS NULL AND b.embedding IS NOT NULL
                ORDER BY b.cue,b.id LIMIT 65""", args):
            budget -= 3 * len(row['embedding']) + 8192 + sum(len(row[k] or '') for k in ('geometry','quality','proof'))
            if budget < 0:
                return []
            rows.append(dict(row, selected=scan['selected']))
    return rows


def _proposal(db, rows, query, ids, stamp, limits, scores, used):
    from .body_identity import independent
    old = [r for r in rows if r['face'] == query and not r['selected']]
    current = [r for r in rows if r['face'] in ids and r['selected']]
    if len(old) != 1 or len(current) != len(ids) or {r['face'] for r in current} != ids:
        return
    owner, scan = old[0]['person'], old[0]['scan']
    if (not owner or owner in used or not writable(db, owner, scan)
            or len({r['scan'] for r in current}) != 1):
        return
    previous = db.execute("SELECT status FROM candidates c WHERE c.scan=? AND " + observation_sql('c') +
                          "=? ORDER BY rowid DESC LIMIT 1", (scan, query)).fetchone()
    if not previous or previous[0] != 'withheld':
        return
    bank = [r for r in rows if r['person'] == owner]
    if (len(bank) != db.execute("SELECT COUNT(*) FROM body_members WHERE person=?", (owner,)).fetchone()[0]
            or {r['face'] for r in bank if r['face'] and not r['face_rejected']} != {query}):
        return
    for r in bank:
        d = json.loads(r['proof'])
        if (r['policy'] != stamp or r['role'] != 'anchor' or r['status'] != 'accepted'
                or d.get('reason') not in ('body_scene_core', 'body_core_attachment') or d.get('global_merge')):
            return
    for r in bank + current:
        mask = evidence(r, paired_face=True)
        if not mask or mask['head'] < 2 or r['face_person']:
            return
        if r['face'] and (not r['face_rejected'] or r['selected']):
            link = retained(r, quality(r))
            if not r['valid_face'] or not link.get('confirmed') or link.get('reason') != 'same_frame_head_torso':
                return
    for group in (bank, current):
        if not limits['support'] <= len(group) == len(independent(group, limits)) <= limits['contact_max_cues']:
            return
    if len(independent(bank + current, limits)) != len(bank) + len(current):
        return
    weakest, gap = 1., 2.
    for a in bank:
        for b in current:
            value = float(scores.compare_query(a, [b])[0])
            if value < limits['floor'] + limits['margin']:
                return
            weakest = min(weakest, value)
            for x, y in ((a, b), (b, a)):
                rivals = [r for r in rows if r['scan'] == y['scan'] and r['cue'] == y['cue'] and r['id'] != y['id']]
                if rivals:
                    gap = min(gap, value - max(float(scores.compare_query(x, [r])[0]) for r in rivals))
                    if gap < limits['margin']:
                        return
    return dict(owner=owner, minimum=weakest, margin=gap if gap < 2 else None,
                witness_ids=sorted(r['id'] for r in bank + current))


def bindings(db, replay, selected, config, mapping):
    """Only choose a label for a birth. No extra face claim or alias is created."""
    from .replay_intervention import omitted
    if not mapping or not replay.execute("SELECT 1 FROM sqlite_temp_master WHERE name='pool_promotions'").fetchone():
        return {}
    data = config.data['sapiensid']
    local, match = data['identities'], data['global_matching']
    if (data['consolidation']['scope'] != 'selected' or not enabled(config) or not active(local)
            or not match['enabled'] or omitted('global_body_merge') or len(selected) > 32):
        return {}
    if replay.execute("SELECT 1 FROM pool_promotions WHERE mode='known_view' LIMIT 1 OFFSET 32").fetchone():
        return {}
    links = [(g, q, ids) for g, q, ids in _links(replay, mapping)
             if not db.execute("SELECT 1 FROM people WHERE id=?", (mapping[g],)).fetchone()]
    if not links:
        return {}
    scans = candidates(db, selected, local['contact_max_cues'])
    limits = dict(local, floor=max(s[k] for s in (local, match) for k in ('match_threshold','cohesion_threshold')),
                  margin=max(.03, local['ambiguity_margin'], match['ambiguity_margin']),
                  support=max(2, local['min_support'], local['contact_birth_support'], match['min_support']))
    rows = _rows(db, scans, contract(config), data['execution']['reference_bytes'])
    if any(n > 64 for n in Counter(r['scan'] for r in rows).values()):
        return {}
    for r in rows:
        r['_vector'] = vector(r)
    used, stamp, scores = set(mapping.values()), policy(config), Scores(config)
    proposals = [(g, p) for g, q, ids in links
                 if (p := _proposal(db, rows, q, ids, stamp, limits, scores, used))]
    counts = Counter(p['owner'] for _, p in proposals)
    groups = Counter(g for g, _, _ in links)
    chosen = {mapping[g]: p for g, p in proposals if groups[g] == counts[p['owner']] == 1}
    return {key: chosen[value] for key, value in mapping.items() if value in chosen}

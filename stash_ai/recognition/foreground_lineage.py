"""Preserve labels after a complete stationary match, never as identity evidence."""
from .body_identity import policy
from .database import encoded
from .foreground_scenes import MAX_SHORTLIST, writable


def capture(db, selected, config):
    """Snapshot labels before a retained rebuild can overwrite either local plan."""
    data = config.data['sapiensid']
    if (data['consolidation']['scope'] != 'retained' or not data['global_matching']['enabled']
            or not 2 <= len(selected) <= MAX_SHORTLIST):
        return {}
    budget = data['execution']['reference_bytes']
    stamp = policy(config)
    result = {}
    for item in selected:
        for index, row in enumerate(db.execute("""SELECT b.id,m.person,m.status,m.policy
                FROM body_observations b JOIN body_members m ON m.observation=b.id
                WHERE b.scan=? AND m.person IS NOT NULL LIMIT 65""", (item['scan'],))):
            oid, owner, status, version = row
            budget -= 512 + 4*(len(oid) + len(owner))
            if index >= 64 or budget < 0:
                return {}
            # A different policy or a tentative claim is a veto, not an empty slot.
            result[oid] = owner if status == 'accepted' and version == stamp else False
    return result


def retain(db, history, ids, updates, stamp, selected):
    """Keep the elected bank, roles and membership. Only change its local label."""
    if not history or not updates or len({o for o, _ in updates}) != 1:
        return
    root = updates[0][0]
    prior = {r['person'] for _, r in updates}
    if len(prior) != 1 or None in prior or root in prior:
        return
    owner, = prior
    returning = {r['id'] for _, r in updates}
    if (not 2 <= len(returning) <= 6 or not 2 <= len(ids - returning) <= 6
            or any(history.get(k) != owner for k in returning)
            or any(history.get(k, owner) != owner for k in ids - returning)
            or any(v in (root, owner) and k not in ids for k, v in history.items())):
        return
    rows = db.execute("""SELECT m.observation,m.person,m.role,m.status,m.policy,b.scan,b.face,
                    json_extract(m.proof,'$.reason'),json_extract(m.proof,'$.global_merge'),
                    json_extract(m.proof,'$.hybrid_merge')
            FROM body_members m JOIN body_observations b ON m.observation=b.id
            WHERE m.person IN (?,?) LIMIT 13""", (root, owner)).fetchall()
    if {r[0] for r in rows} != ids:
        return
    scans = {}
    for oid, person, role, status, version, scan, face, reason, global_merge, hybrid in rows:
        wanted = ((owner, 'auxiliary', 'mask_group_confirmed') if oid in returning else
                  (root, 'anchor', 'body_scene_core'))
        if ((person, role, reason) != wanted or face or global_merge or hybrid
                or scan not in selected or status != 'accepted' or version != stamp
                or scans.setdefault(person, scan) != scan):
            return
    if len(set(scans.values())) != 2 or not all(writable(db, p, s) for p, s in scans.items()):
        return
    # Keep body_origins unchanged. A future independent replay must prove this
    # return again before deciding to use the same label across the boundary.
    db.execute("""UPDATE body_members SET person=?,proof=json_set(proof,'$.person',?,
               '$.retained_body_label',json('true'),'$.local_bank_owner',?)
               WHERE observation IN (SELECT value FROM json_each(?))""",
               (owner, owner, root, encoded(sorted(ids - returning))))
    return owner, scans[root]

"""Membership is not authority to train strict identity references.

The latest derived decision describes the current membership. Old databases
with membership-only evidence keep their legacy anchor behavior; an explicit
contextual decision can never silently acquire strict reference authority.
"""

STRICT_REASONS = ('candidate_group', 'known_identity', 'cross_scene_identity',
                  'cross_scene_provisional', 'historical_identity')


def owner_filter(owners, *, by_observation=False):
    """Expose singleton probes to SQLite's person index without forcing a plan."""
    from .database import encoded
    owners = list(owners)
    if len(owners) == 1 and not by_observation:
        return 'm.person = ?', owners[0]
    return 'm.person IN (SELECT value FROM json_each(?))', encoded(owners)


def observation_sql(alias):
    return (f"CAST(CASE WHEN json_valid({alias}.payload) THEN "
            f"json_extract({alias}.payload,'$.observation') END AS TEXT)")


def latest_candidate_rowid(observation):
    """Look up the terminal decision across policies using the observation index."""
    return (f"(SELECT n.rowid FROM candidates n WHERE {observation_sql('n')}={observation} "
            "ORDER BY n.rowid DESC LIMIT 1)")


def strict_sql(observation='o', member='m'):
    reasons = ','.join(repr(reason) for reason in STRICT_REASONS)
    return (f"COALESCE((SELECT CASE WHEN c.status='accepted' AND c.person={member}.person "
            f"AND json_extract(c.payload,'$.reason') IN ({reasons}) THEN 1 ELSE 0 END "
            f"FROM candidates c WHERE {observation_sql('c')}={observation}.id "
            f"ORDER BY c.rowid DESC LIMIT 1),{member}.person IS NOT NULL)")


def index(db):
    # Disposable malformed candidate JSON must not prevent evidence recovery.
    db.execute('CREATE INDEX IF NOT EXISTS candidates_reference_observation '
               'ON candidates(' + observation_sql('candidates').replace('candidates.', '') + ')')
    db.execute("CREATE INDEX IF NOT EXISTS candidates_unresolved_pool ON candidates("
               "CASE WHEN json_valid(payload) THEN json_extract(payload,'$.reason') END,scan) "
               "WHERE status='withheld'")


def verified_sql(observation='o',member='m'):
    """Only direct strict-matched auxiliary confirmations can seed a view."""
    return (f"COALESCE(json_extract({observation}.quality,'$.small_face_query'),0)=0 AND "
            f"COALESCE((SELECT c.status='accepted' AND c.person={member}.person "
            "AND json_extract(c.payload,'$.reason')='auxiliary_identity' "
            f"FROM candidates c WHERE {observation_sql('c')}={observation}.id "
            "ORDER BY c.rowid DESC LIMIT 1),0)")


def global_body_anchor_sql(member='m'):
    return f"({member}.role='anchor' AND json_extract({member}.proof,'$.reference_scope') IS NOT 'scene')"


def same_scene_face_sql():
    """Only the latest accepted association with this owner in this scan qualifies."""
    return ("COALESCE((SELECT c.status='accepted' AND c.person=m.person AND c.scan=o.scan "
            "AND json_extract(c.payload,'$.reason')='same_scene_identity' "
            f"FROM candidates c WHERE {observation_sql('c')}=o.id ORDER BY c.rowid DESC LIMIT 1),0)")


def attachment_sql(observation='o',member='m'):
    """Only currently accepted non-strict, non-direct-auxiliary memberships."""
    reasons=','.join(repr(r) for r in STRICT_REASONS+('auxiliary_identity',))
    return (f"COALESCE((SELECT c.status='accepted' AND c.person={member}.person "
            f"AND json_extract(c.payload,'$.reason') NOT IN ({reasons}) "
            f"FROM candidates c WHERE {observation_sql('c')}={observation}.id "
            "ORDER BY c.rowid DESC LIMIT 1),0)")

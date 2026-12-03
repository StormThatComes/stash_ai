"""Validate face cohort transfers against frozen memberships before publishing them."""
from .anchor_views import _competing_anchor
from .clustering import Group, _similarities, core_floor, strict_reference_admission, vector
from .database import encoded
from .decision_resolution import pending_conflicts
from .independent_evidence import count, grouped_counts
from .query_support import eligible
from .reference_selection import select


def support(db, *, separated=False):
    return grouped_counts(db.execute(
        'SELECT q.source,o.scan,o.seconds,o.quality FROM cohort_claims q '
        'JOIN observations o ON o.id=q.observation WHERE q.veto IS NULL' +
        (' AND q.separated=1' if separated else '')), 'source')


def insufficient(db, config, minimum, *, separated=False):
    def rows():
        return db.execute(
            'SELECT o.id,o.scan,o.seconds,o.quality,o.dimensions,o.embedding,q.source,q.target,q.mode,q.medoids '
            'FROM cohort_claims q JOIN observations o ON o.id=q.observation '
            'WHERE q.veto IS NULL' + (' AND q.separated=1' if separated else '') +
            ' ORDER BY o.embedding,o.geometry,o.id')
    supported = eligible(rows, config, key=lambda row: (row['source'], row['target'], row['mode']),
                         prototype=lambda row: row['medoids'],
                         minimum=lambda family: minimum if family[2] == 'view' else 1)
    return [row['id'] for row in rows() if row['id'] not in supported]


def residual_core(db, source, config):
    """Prove the remaining group from its own independent, unclaimed strict anchors."""
    grouping = config.data['clustering']
    settings = config.data['recognition']
    remainder = (' FROM members m JOIN observations o ON o.id=m.observation '
                 'JOIN scans s ON s.id=o.scan WHERE m.person=? AND NOT EXISTS '
                 '(SELECT 1 FROM cohort_claims q WHERE q.observation=o.id)')
    strict = remainder + ' AND ' + strict_reference_admission(grouping)
    votes = count(db.execute('SELECT o.scan,o.seconds,o.quality' + strict, (source,)))
    if votes < max(2, settings['min_identity_support']):
        return None
    samples = select(db.execute(
        'SELECT o.id,o.scan,o.seconds,o.geometry,o.embedding,o.dimensions,o.quality,s.scene' + strict +
        ' ORDER BY CAST(s.scene AS INTEGER),s.scene,o.cue,o.seconds,o.geometry,o.embedding,o.id',
        (source,)), grouping['max_samples_per_person'])
    core = Group(source, [sample for _, sample in samples], True, tuple(key for key, _ in samples))
    floor = core_floor(core.samples, settings['match_threshold'])
    for row in db.execute('SELECT o.dimensions,o.embedding' + remainder, (source,)):
        mean, low = _similarities(core, vector(row))
        if mean < floor or low < grouping['cohesion_threshold']:
            return None
    return core


def mark_separated_claims(db, core):
    rows = db.execute(
        "SELECT o.dimensions,o.embedding,q.observation,q.target,json_extract(q.proof,'$.mean_score') AS score,"
        "json_extract(q.proof,'$.ambiguity_margin') AS margin FROM cohort_claims q "
        'JOIN observations o ON o.id=q.observation WHERE q.source=?', (core.identifier,))
    winners = [row['observation'] for row in rows
               if not _competing_anchor([core], row['target'], vector(row), row['score'], row['margin'])]
    db.executemany('UPDATE cohort_claims SET separated=1 WHERE observation=?', ((key,) for key in winners))


def screen_conflicts(db, config):
    # Include incumbents even if another proposal might later move them. A veto or
    # a failed majority must never restore a simultaneous rival after validation.
    rows = db.execute(
        'WITH cues AS (SELECT DISTINCT q.target,o.scan,o.cue FROM cohort_claims q '
        'JOIN observations o ON o.id=q.observation) '
        'SELECT q.target AS person,o.scan,o.cue,o.id,o.geometry,o.dimensions,o.embedding,1 AS proposed '
        'FROM cohort_claims q JOIN observations o ON o.id=q.observation UNION ALL '
        'SELECT m.person,o.scan,o.cue,o.id,o.geometry,o.dimensions,o.embedding,0 FROM cues k '
        'JOIN observations o ON o.scan=k.scan AND o.cue=k.cue JOIN members m ON m.observation=o.id '
        'WHERE m.person=k.target AND o.rejected IS NULL ORDER BY person,scan,cue,id')
    for row, proof in pending_conflicts(rows, config):
        if row['proposed']:
            db.execute("UPDATE cohort_claims SET veto='co_present_identity_conflict',conflict=? WHERE observation=?",
                       (encoded(proof), row['id']))


def finalize(db, config, policy, history, bindings, proposed, totals, selected_only):
    screen_conflicts(db, config)
    minimum = config.data['clustering']['view_attach_min_support']
    db.executemany("UPDATE cohort_claims SET veto='cohort_insufficient_support' WHERE observation=?",
                   ((key,) for key in insufficient(db, config, minimum)))
    final = support(db)
    db.executemany('UPDATE cohort_claims SET separated=0 WHERE observation=?',
                   ((key,) for key in insufficient(db, config, minimum, separated=True)))
    split_support = support(db, separated=True)
    plans = {}
    for source, votes in final.items():
        preserve = source in split_support
        if preserve or votes * 2 > totals[source]:
            plans[source] = dict(source=source, proposed_independent_support=proposed[source],
                                 accepted_independent_support=split_support.get(source, votes), total_support=totals[source],
                                 source_retained=preserve, frozen=True, selected_only=selected_only)
    # A frozen historical target may also own a local source. Remove only the
    # original memberships before attaching anything to any target.
    for source, proof in plans.items():
        if not proof['source_retained']:
            db.execute("UPDATE candidates SET person=NULL,status='withheld',payload=json_set(payload,"
                       "'$.prior_reason',json_extract(payload,'$.reason'),'$.reason','cohort_unresolved',"
                       "'$.cohort_resolution',json(?)) WHERE policy=? AND person=?", (encoded(proof), policy, source))
            db.execute('DELETE FROM members WHERE person=?', (source,))
    for source, proof in plans.items():
        _apply_claims(db, source, history, proof, bindings)
    return proposed.keys() - {source for source, proof in plans.items() if not proof['source_retained']}


def _apply_claims(db, source, history, proof, bindings):
    selected = proof['selected_only']
    reason = 'selected_cohort_identity' if selected else 'historical_cohort_identity'
    field = '$.shared_reference' if selected else '$.historical_reference'
    summary = encoded(proof)
    for row in db.execute('SELECT * FROM cohort_claims WHERE source=? ORDER BY observation', (source,)):
        target = row['target']
        if proof['source_retained'] and not row['separated']:
            continue
        if row['veto']:
            if not proof['source_retained']:
                db.execute("UPDATE candidates SET payload=json_set(payload,'$.reason',?, ?,json(?)) WHERE id=?",
                           (row['veto'], field, row['proof'], row['candidate']))
                if row['conflict']:
                    db.execute("UPDATE candidates SET payload=json_set(payload,'$.prior_reason',?,"
                               "'$.decision_conflict',json(?)) WHERE id=?", (reason, row['conflict'], row['candidate']))
            continue
        db.execute('INSERT OR IGNORE INTO people VALUES (?,?,?,?,?,?)', history.people[target])
        db.execute("UPDATE candidates SET person=?,status='accepted',payload=json_set(payload,'$.prior_reason',"
                   "CASE WHEN person IS NULL THEN json_extract(payload,'$.prior_reason') ELSE json_extract(payload,'$.reason') END,"
                   "'$.reason',?, ?,json(?),'$.cohort_resolution',json(?)) WHERE id=?",
                   (target, reason, field, row['proof'], summary, row['candidate']))
        db.execute('INSERT INTO members(observation,person) VALUES (?,?) '
                   'ON CONFLICT(observation) DO UPDATE SET person=excluded.person', (row['observation'], target))
        bindings[target] = target

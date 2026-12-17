"""Final frozen repairs can alias references, never train new appearances."""
from dataclasses import replace

from .clustering import _groups, matching_policy
from .config import plain
from .global_views import catalogue, consolidation_plan, merge_views
from .identity_merges import canonical
from .reference_usage import ReferenceUsage
from .strict_partition import summary_views


def finalize(database, config, mapping, history):
    if not config.data['clustering']['anchor_view_matching']:
        return
    db = database.connection
    if not db.execute("SELECT 1 FROM candidates WHERE json_extract(payload,"
            "'$.global_view_consolidation.blocker')='incomplete_strong_component' LIMIT 1").fetchone():
        return
    first = db.execute('SELECT scope,namespace FROM scans LIMIT 1').fetchone()
    if first is None:
        return
    usage = ReferenceUsage(config.data['clustering']['max_reference_bytes'])
    groups = _groups(db, *first, config.data['clustering'], usage=usage)
    local = {g.identifier for g in groups}
    # Unselected historical identities stay competitors. Repairing them requires
    # a replay including their source scenes, rather than a partial strict bank.
    protected = {g.identifier for g in groups if mapping.get(g.identifier) in history.people}
    from .reference_roles import strict_sql
    auxiliary = {r[0] for r in db.execute('SELECT DISTINCT m.person FROM members m '
        'JOIN observations o ON o.id=m.observation WHERE NOT (' + strict_sql() + ')')}
    external = tuple(g for g in history.groups if g.identifier not in local)
    summaries = summary_views(tuple(groups)+external, usage)
    views = catalogue(db, config, *first, usage=usage, complete=True)
    views += tuple(v for v in history.views if v.authority == 'strict' and v.group.identifier not in local)
    strict_data = plain(config.data)
    strict_data['recognition']['min_merge_support'] = 1
    strict_data['clustering'].update(view_match_threshold=strict_data['recognition']['match_threshold'],
        view_cohesion_threshold=strict_data['clustering']['cohesion_threshold'],
        view_ambiguity_margin=strict_data['recognition']['ambiguity_margin'])
    strict = replace(config, data=strict_data)
    # A formerly incomplete component can become complete after other
    # resolutions. Retry once, on both frozen routes, only for untouched
    # members of the same original component. Never extend an alias chain.
    original = {}
    for p, token in db.execute("SELECT DISTINCT person,json_extract(payload,'$.global_view_consolidation.component_context') "
            "FROM candidates WHERE json_extract(payload,'$.global_view_consolidation.blocker')='incomplete_strong_component'"):
        if token:
            original.setdefault(p, set()).add(token)
    merged = {p for pair in db.execute('SELECT source,target FROM identity_merges') for p in pair}
    retry = {}
    proposals = []
    from .subcomponent_review import Review, blocker
    review = Review(db, mapping)

    def rejected(people):
        return blocker(db, config, people, local, protected, mapping)

    def simulate(parent, plans, allowed, available):
        # The planner already checks every eligible outsider. Only examine
        # newly selected complete sets, without feeding them into proposals.
        from .view_plan_review import alternatives
        from .global_views import _cooccurs
        from itertools import combinations
        variants = alternatives(plans)
        for plan in plans:
            group = plan['people']
            if group in allowed or not variants[group]['selected']:
                continue
            reason = rejected(set(group))
            if not available:
                reason = 'graph_incomplete'
            if not reason and any(_cooccurs(db, a, b, config) for a,b in combinations(group, 2)):
                reason = 'face_copresence'
            review.note(plan, reason or plan.get('blocker') or 'simulation_only', simulated=True)

    for bank, policy in ((summaries, strict), (views, config)):
        tracing = policy is config
        for decision in consolidation_plan(db, bank, policy, trace=simulate if tracing else None,
                                            review_rivals=tracing):
            people = set(decision['people'])
            if decision['outcome'] != 'merge':
                review.note(decision, decision.get('blocker') or 'not_selected')
            if decision['outcome'] == 'merge':
                reason = rejected(people)
                if reason:
                    review.note(decision, reason)
                    continue
                if decision['partition_strategy'] == 'complete_component':
                    if (people & (merged | auxiliary) or not all(p in original for p in people)
                            or not set.intersection(*(original[p] for p in people))):
                        review.note(decision, 'existing_alias' if people & merged else
                                    'auxiliary_member' if people & auxiliary else 'different_origin')
                        continue
                    retry.setdefault(decision['people'], []).append((bank, policy, decision))
                    continue
                if auxiliary.intersection(people):
                    from itertools import combinations
                    from .global_views import _cooccurs
                    if any(_cooccurs(db, a, b, config) for a, b in combinations(sorted(people), 2)):
                        review.note(decision, 'face_copresence')
                        continue
                proposals.append((bank, policy, decision))
    for entries in retry.values():
        if len(entries) == 2:
            bank, policy, decision = entries[0]
            proposals.append((bank, policy, dict(decision, partition_strategy='post_alias_dual_confirmation')))
        else:
            review.note(entries[0][2], 'missing_dual_confirmation')
    # Different frozen routes must not claim overlapping incompatible repairs.
    conflicted = set()
    for _, _, left in proposals:
        for _, _, right in proposals:
            if left['people'] != right['people'] and set(left['people']).intersection(right['people']):
                conflicted.update(left['people']);conflicted.update(right['people'])
    applied = set()
    redirects = {}

    def apply(bank, policy, decision):
        pair = decision['people']
        if conflicted.intersection(pair):
            review.note(decision, 'overlapping_proposals')
            return
        if pair in applied:
            return
        merge_views(database, bank, policy, matching_policy(config), plan=(decision,),
                    evidence_field='final_subcomponent_merge')
        # merge_views may refuse the frozen plan if a current witness disappeared.
        roots = {canonical(db, p) for p in pair}
        if len(roots) != 1:
            review.note(decision, 'commit_evidence_failed')
            return
        review.note(decision,'applied')
        applied.add(pair)
        target = roots.pop()
        # Binding already selected stable labels. Keep the oldest real label,
        # using the deterministic replay order only for newly born identities.
        def age(person):
            prior = db.execute('SELECT created FROM old_people WHERE id=?', (mapping[person],)).fetchone()
            return (0, prior[0], mapping[person]) if prior else (1, db.execute(
                'SELECT created FROM people WHERE id=?', (person,)).fetchone()[0], mapping[person])
        survivor = min(pair, key=age)
        mapping[target] = mapping[survivor]
        redirects.update((p, target) for p in pair if p != target)

    for entry in proposals:
        apply(*entry)
    from .view_recheck import recheck
    # Materialize all proposals before writing. There is deliberately no
    # recursion and no second catalogue built from the new assignments.
    for frozen, plan in tuple(recheck(db, config, views, redirects, rejected, review)):
        apply(frozen, config, plan)
    review.save()
    return bool(applied)

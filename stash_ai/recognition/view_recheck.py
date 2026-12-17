"""One affected-component pass over the original strict witnesses."""
from collections import Counter, defaultdict
from dataclasses import replace
from itertools import combinations, product

from .database import encoded
from .global_views import _cooccurs_sql, cohort_evidence, consolidation_plan
from .reference_roles import strict_sql


def _current(db, view, owner):
    witnesses = set(view.source_ids)
    if not witnesses or view.medoid not in witnesses:
        return False
    return db.execute(
        'SELECT count(*) FROM members m JOIN observations o ON o.id=m.observation '
        'WHERE m.person=? AND o.id IN (SELECT value FROM json_each(?)) '
        'AND o.rejected IS NULL AND ' + strict_sql(),
        (owner, encoded(sorted(witnesses)))).fetchone()[0] == len(witnesses)


def _check(db, config, people, originals, by_owner, rejected, audit):
    reason = rejected(set(people))
    if reason:
        return reason
    if any(_cooccurs_sql(db, a, b, config) for a, b in combinations(people, 2)):
        return 'face_copresence'
    # A canonical edge can be supported by only one half of an earlier
    # merge. Require direct evidence from every pre-pass constituent.
    sources = sorted(p for owner in people for p in originals[owner])
    if config.data['sapiensid']['identities']['enabled']:
        from .view_diagnostics import physical_overlap
        if any(physical_overlap(db, pair) == 'distinct_or_unresolved'
               for pair in combinations(sources, 2)):
            return 'body_copresence'
    if any(not by_owner[p] for p in sources):
        return 'missing_frozen_owner'
    for a, b in combinations(sources, 2):
        # Keep a single reproducible witness for the first unsupported
        # constituent pair. A later successful view overrides earlier failures.
        first = best = best_rank = None
        failures = Counter()
        attempts = 0
        for x, y in product(by_owner[a], by_owner[b]):
            evidence = cohort_evidence(db, x, y, config)
            attempts += 1
            if not evidence['blockers']:
                break
            failures.update(evidence['blockers'])
            if first is None:
                first = evidence
            # Prefer fewer vetoes, then the best cross-mean margin against
            # both floors. A tie keeps the initial stable traversal order.
            floor = evidence.get('internal_floor')
            required = evidence['threshold'] if floor is None else max(floor, evidence['threshold'])
            rank = (-len(evidence['blockers']), evidence['mean_cross_similarity'] - required,
                    evidence['minimum_cross_similarity'], evidence['match_score'])
            if best_rank is None or rank > best_rank:
                best_rank = rank
                best = dict(witnesses=evidence['medoids'], blockers=evidence['blockers'],
                            score=evidence['match_score'], threshold=evidence['threshold'],
                            minimum=evidence['minimum_cross_similarity'], mean=evidence['mean_cross_similarity'],
                            internal_floor=floor, mean_margin=rank[1])
        else:
            audit['frozen_pair'] = dict(owners=[a, b], witnesses=first['medoids'],
                first_blocker=first['blockers'][0], attempts=attempts,
                internal_floor=first.get('internal_floor'), blocker_counts=dict(failures), best_rejected=best,
                score=first['match_score'], threshold=first['threshold'],
                minimum=first['minimum_cross_similarity'], mean=first['mean_cross_similarity'])
            return 'missing_frozen_pair'
    for owner in people:
        for p in originals[owner]:
            if any(not _current(db, v, owner) for v in by_owner[p]):
                return 'stale_frozen_witness'


def recheck(db, config, views, redirects, rejected, review):
    """Relabel immutable views without pooling samples or building new prototypes."""
    if not redirects:
        return
    originals, by_owner = defaultdict(set), defaultdict(list)
    bank = []
    for p, root in redirects.items():
        originals[root].update((p, root))
    for view in views:
        owner = view.group.identifier
        root = redirects.get(owner, owner)
        originals[root].add(owner)
        by_owner[owner].append(view)
        bank.append(replace(view, group=replace(view.group, identifier=root)))
    focus = set(redirects.values())
    # The focused planner still evaluates every outsider, including history.
    plans = consolidation_plan(db, bank, config, focus=focus,
                               cooccurs=lambda a, b: _cooccurs_sql(db, a, b, config))
    for plan in plans:
        people = plan['people']
        if not focus.intersection(people):
            continue
        plan = dict(plan, replay='after_redirect')
        reason = plan['blocker'] or _check(db, config, people, originals, by_owner, rejected, plan)
        review.note(plan, 'recheck_' + (reason or 'owner_change_supported'))
        if not reason:
            yield bank, dict(plan, partition_strategy='frozen_owner_recheck')

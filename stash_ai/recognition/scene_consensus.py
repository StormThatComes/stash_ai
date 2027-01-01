"""One frozen face pass after body ownership has settled.

Candidates are original strict banks. An inferred body, a recovered face or
a newly merged component cannot nominate another merge in this pass.
"""
from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations

import numpy as np

from .database import encoded
from .inspection_runtime import check_cancelled


@dataclass(frozen=True)
class Pair:
    mean: float
    minimum: float
    tail: float
    peak: float
    support: tuple
    # (mean, independent support on each side) per common scan
    local: tuple = ()
    reciprocal: float = -1.


def local_match(pair, config):
    face, grouping = config.data['recognition'], config.data['clustering']
    bonus = grouping['same_scene_match_bonus']
    required = max(2, grouping['same_scene_min_support'], face['min_merge_support'])
    margin = face['ambiguity_margin']
    floor = max(.10, config.data['sapiensid']['matching']['face_floor'],
                max(face['match_threshold'], grouping['cohesion_threshold']) - bonus + margin / 2)
    if bonus <= 0 or min(pair.support) > 2 * required or pair.mean < floor or pair.minimum < -min(.02,margin):
        return False
    # A rare weak tail needs both bank and local means above the full view
    # threshold, plus a clear peak. A strong isolated frame is insufficient.
    tail_floor = grouping['view_cohesion_threshold'] - bonus / 2
    if pair.tail < max(.03, tail_floor):
        if pair.tail < max(.02, tail_floor) or pair.peak < face['match_threshold'] + 2 * margin:
            return False
        floor = max(floor,grouping['view_match_threshold'],.125)
        if pair.mean < floor:
            return False
    # Two small banks need support on both sides even at their weakest edge.
    balanced = min(pair.support) >= 2 * required and pair.minimum >= margin
    if not balanced and pair.peak < face['match_threshold'] + margin:
        return False
    return any(mean >= floor and min(counts) >= required for mean, counts in pair.local)


def _by_scan(db, group):
    from .independent_evidence import representatives
    records = {r['id']:r for r in db.execute(
        'SELECT id,scan,cue,quality,seconds FROM observations WHERE id IN (SELECT value FROM json_each(?))',
        (encoded(group.sample_ids),))}
    if len(records) != len(group.sample_ids):
        return {}
    # Use distinct frames, timestamps and crops, including legacy evidence.
    ids = {row['id'] for row in representatives(records.values())}
    seen, units = set(), defaultdict(list)
    for i, oid in enumerate(group.sample_ids):
        row = records[oid]
        key = row['scan'], row['cue']
        if oid in ids and key not in seen:
            units[row['scan']].append(i)
            seen.add(key)
    return dict(units)


def measure(left, right, a, b):
    x, y = np.asarray(left.samples), np.asarray(right.samples)
    values = x @ y.T
    shared = tuple((float(values[np.ix_(a[key], b[key])].mean(dtype=np.float64)),
                    (len(a[key]), len(b[key]))) for key in sorted(a.keys() & b.keys()))
    unique = values[np.ix_([i for scan in a.values() for i in scan], [i for scan in b.values() for i in scan])]
    return Pair(float(unique.mean(dtype=np.float64)), float(values.min()), float(np.quantile(unique, .05)),
                float(unique.max()), (sum(map(len,a.values())), sum(map(len,b.values()))), shared,
                min(float(np.median(unique.max(axis=axis))) for axis in (0, 1)))


def _local_pairs(groups, sources):
    scans = defaultdict(list)
    for owner in sorted(groups):
        for scan in sources[owner]:
            scans[scan].append(owner)
    for scan, owners in scans.items():
        check_cancelled()
        for a,b in combinations(owners,2):
            if min(sources[a].keys() & sources[b].keys()) == scan:
                yield a,b


class _Incomplete(Exception):
    """Stop the optional pass instead of accepting a partial rival set."""


def direct_support(groups, sources, source, target, core, pair, config):
    """Every original query must independently match the original local bank."""
    face, grouping = config.data['recognition'], config.data['clustering']
    if not grouping['same_scene_match_bonus'] or len(sources[source]) != 1:
        return
    scan, = sources[source]
    required = max(2, grouping['same_scene_min_support'], grouping['view_min_support'],
                   face['min_merge_support'])
    queries, witnesses = sources[source][scan], sources[target].get(scan, ())
    # The leaf cannot become the survivor.
    if (not required <= len(queries) <= 2 * required
            or len(queries) != len(groups[source].samples) or len(witnesses) < 2 * required):
        return
    match = max(face['match_threshold'], grouping['cohesion_threshold'], grouping['view_match_threshold'])
    margin = max(face['ambiguity_margin'], grouping['view_ambiguity_margin'], 1e-6)
    largest = all(len(groups[p].samples)<len(groups[target].samples) for p in core if p!=target)
    if not largest:
        # A local bank can be smaller than the eventual cross-scene survivor.
        # Require strong body corroboration and direct local evidence before any alias exists.
        if (len(queries) < max(3,required) or len(witnesses) < 4*required
                or not local_match(pair,config) or pair.minimum < margin
                or pair.tail < max(.05,2*margin) or pair.peak < 2*match):
            return
    elif pair.tail < 0 or not any(mean >= match for mean, _ in pair.local):
        return
    votes = []
    for i in queries:
        check_cancelled()
        query = groups[source].samples[i]
        best = sorted(((float(query @ groups[target].samples[j]), groups[target].sample_ids[j])
                       for j in witnesses), reverse=True)[:required]
        low = best[-1][0]
        if low < match + margin:
            return
        # The best competing sample is considered even for a non-nominated owner.
        rival = max((float(query @ v) for p,g in groups.items() if p not in (source,target)
                     for v in g.samples), default=-1.)
        mean = sum(v for v,_ in best)/required
        if (low if largest else mean) - rival <= margin:
            return
        votes.append(dict(observation=groups[source].sample_ids[i], witnesses=[oid for _,oid in best],
                          minimum=low, mean=mean, rival=rival))
    return dict(source=source, target=target, threshold=match, margin=margin, votes=votes,
                require_local_body=not largest, scan=scan)


def _plans(db, config, scope, namespace):
    from .clustering import _groups
    from .global_views import _cooccurs
    from .reference_compatibility import fallback_sql
    from .reference_usage import ReferenceUsage
    from .scanning import scan_identity
    from .view_diagnostics import physical_overlap

    usage = ReferenceUsage(config.data['clustering']['max_reference_bytes'])
    groups = {g.identifier:g for g in _groups(db,scope,namespace,config.data['clustering'],usage=usage,
              scan_policy=scan_identity(config, namespace), compatibility=fallback_sql(db, config, namespace))}
    execution = config.data['sapiensid']['execution']
    # Decline the entire optional pass on an incomplete catalogue or comparison
    # budget. Never make a rival vanish by truncating a sorted list of pairs.
    if len(groups) < 2 or any(len(g.samples) > 256 for g in groups.values()):
        return ()
    from .strict_cohorts import nominations, cohorts, strong
    from itertools import chain
    from .memory_size import size

    budget = execution['plan_bytes']
    usage = sum(len(g.samples) * 192 + len(g.samples[0]) * 8 + 1024 for g in groups.values())
    if usage > budget // 2:
        return ()
    sources = {p:_by_scan(db,g) for p,g in groups.items()}
    if not all(sources.values()) or len(groups) * (len(groups)-1) // 2 > execution['max_witness_comparisons']:
        return ()
    pairs = {}
    contested = {}
    remaining = execution['max_witness_comparisons']

    def check(a,b):
        nonlocal remaining, usage
        if (a,b) not in pairs:
            check_cancelled()
            remaining -= len(groups[a].samples) * len(groups[b].samples)
            if len(pairs) >= execution['max_candidate_pairs'] or remaining < 0:
                raise _Incomplete
            pair = None
            if not _cooccurs(db,a,b,config):
                overlap = physical_overlap(db, (a,b))
                pair = measure(groups[a],groups[b],sources[a],sources[b])
                if overlap not in ('no_body_overlap','same_detector_link'):
                    from .consensus_occupancy import withdrawals
                    plan = withdrawals(db, (a,b), pair, config) if overlap == 'distinct_or_unresolved' else None
                    if plan:
                        contested[a,b] = plan
                        usage += size(plan)
                    else:
                        pair = None
            usage += 1024 + size(pair.local) if pair else 256
            if usage > budget // 2:
                raise _Incomplete
            pairs[a,b] = pair
        return pairs[a,b]

    def verify(source, target, core):
        nonlocal remaining
        pair = pairs[tuple(sorted((source, target)))]
        if not strong(pair, config):
            return
        cost = len(groups[source].samples) * sum(len(g.samples) for g in groups.values())
        remaining -= cost
        if remaining < 0:
            raise _Incomplete
        return direct_support(groups, sources, source, target, core, pair, config)

    proposals = []
    try:
        for a,b in chain(_local_pairs(groups,sources), nominations(groups,sources,config)):
            check(a,b)
        for people, links in cohorts(pairs,check,config,verify=verify):
            for link in links:
                if plan := contested.get(tuple(link['people'])):
                    link['withdrawals'] = plan
                if challenge := link.get('local_challenge'):
                    a, b = link['people']
                    common = sources[a].keys() & sources[b].keys()
                    if len(common) == 1:
                        challenge['scan'] = next(iter(common))
            usage += size(links)
            if usage > budget:
                raise _Incomplete
            proposals.append((people, {p:groups[p].sample_ids for p in people}, links))
    except _Incomplete:
        return ()
    return proposals, remaining


def finalize(db,config,scope,namespace,selection,result):
    """Feed only fully selected disjoint proposals to the normal alias writer."""
    from .body_global import _scenes
    from .body_global_banks import banks
    from .body_face_witnesses import current, proof_fields
    from .final_body_pass import checked_root
    from .memory_size import size
    from .replay_intervention import omitted

    grouping = config.data['clustering']
    if (not config.data['sapiensid']['global_matching']['enabled']
            or not all(grouping[k] for k in ('anchor_view_matching','strict_appearance_matching','adaptive_view_witnesses'))
            or omitted('global_view_merge') or omitted('global_body_merge')
            or result.get('incomplete_reference_scenes') or result.get('incompatible_body_reference_scenes')):
        return ()
    planned = _plans(db,config,scope,namespace)
    if not planned or not planned[0]:
        return ()
    plans, remaining = planned
    bank = banks(db,config,scope,namespace)
    limit = config.data['sapiensid']['execution']['plan_bytes']
    from .strict_cohorts import corroborated
    from .body_global_search import Evidence
    from collections import Counter
    cache = config.data['sapiensid']['execution']['witness_cache_bytes']
    comparison = Evidence(db, config, cache, Counter())
    comparison.limit = remaining
    working = size(result) + size(plans)
    decisions = []
    for people, refs, links in plans:
        if not _scenes(db,people) <= selection:
            continue
        if any(checked_root(db,p,scope,namespace) != p or any(bank.get(p,{}).get(k)
               for k in ('missing_original','stale_policy','provisional','foreground_query')) for p in people):
            continue
        from .resource_errors import ResourceLimit
        try:
            if not corroborated(links, bank, comparison, config):
                continue
        except ResourceLimit:
            return ()
        evidence = {}
        for p in people:
            if p in bank:
                evidence[p] = bank[p]
            else:
                from itertools import islice
                faces = list(islice(current(db, p, grouping, '[]', limit, working), limit // 512 + 1))
                if None in faces or len(faces) > limit // 512:
                    break
                evidence[p] = dict(faces=faces, cores=[])
        if len(evidence) != len(people):
            continue
        proof = proof_fields(evidence, people, limit, working)
        cores = {p:[r['id'] for c in evidence[p]['cores'] for r in c] for p in people}
        decision = dict(people=list(people), outcome='merge', blockers=[], nearest_rival=None, cores=cores,
                        strict_consensus=dict(references=refs, links=links, support={p:len(refs[p]) for p in people}), **proof)
        working += size(decision)
        if working > limit:
            return ()
        decisions.append(decision)
    result['decisions'].extend(decisions)
    return decisions

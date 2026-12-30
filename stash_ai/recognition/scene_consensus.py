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


def local_match(pair, config):
    face, grouping = config.data['recognition'], config.data['clustering']
    bonus = grouping['same_scene_match_bonus']
    required = max(2, grouping['same_scene_min_support'], face['min_merge_support'])
    margin = face['ambiguity_margin']
    floor = max(.10, max(face['match_threshold'], grouping['cohesion_threshold']) - bonus + margin / 2)
    if (bonus <= 0 or min(pair.support) > 2 * required or pair.mean < floor
            or pair.minimum < -min(.02, margin)
            or pair.tail < max(.03, grouping['view_cohesion_threshold'] - bonus / 2)):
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
                float(unique.max()), (sum(map(len,a.values())), sum(map(len,b.values()))), shared)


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


def _pairs(groups, sources, config):
    yield from _local_pairs(groups, sources)


def components(edges, scores, config):
    """Only disjoint pairs, with a margin against every other scene owner."""
    margin = max(1e-6, config.data['recognition']['ambiguity_margin'])
    for (a,b), score in sorted(edges.items()):
        if all(all(rival == other or score - value >= margin for value, rival in scores[owner])
               for owner, other in ((a,b),(b,a))):
            yield a,b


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
    sources = {p:_by_scan(db,g) for p,g in groups.items()}
    if not all(sources.values()):
        return ()
    edges, scores, measurements = {}, defaultdict(list), {}
    remaining = execution['max_witness_comparisons']
    limit = min(execution['max_candidate_pairs'], execution['plan_bytes'] // 4096)
    for index,(a,b) in enumerate(_pairs(groups,sources,config)):
        check_cancelled()
        remaining -= len(groups[a].samples) * len(groups[b].samples)
        if index >= limit or remaining < 0:
            return ()
        pair = measure(groups[a],groups[b],sources[a],sources[b])
        if _cooccurs(db,a,b,config) or physical_overlap(db,(a,b)) not in ('no_body_overlap','same_detector_link'):
            continue
        for owner, other in ((a,b),(b,a)):
            scores[owner].append((pair.mean,other))
        if local_match(pair, config):
            edges[a,b] = pair.mean
            measurements[a,b] = pair
    proposals = []
    for people in components(edges,scores,config):
        links = [dict(people=[a,b], **vars(measurements[a,b])) for a,b in combinations(people,2)]
        proposals.append((people, {p:groups[p].sample_ids for p in people}, links))
    return proposals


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
    plans = _plans(db,config,scope,namespace)
    if not plans:
        return ()
    bank = banks(db,config,scope,namespace)
    limit = config.data['sapiensid']['execution']['plan_bytes']
    working = size(result)
    decisions = []
    for people, refs, links in plans:
        if not _scenes(db,people) <= selection:
            continue
        if any(checked_root(db,p,scope,namespace) != p or any(bank.get(p,{}).get(k)
               for k in ('missing_original','stale_policy','provisional','foreground_query')) for p in people):
            continue
        evidence = {}
        for p in people:
            if p in bank:
                evidence[p] = bank[p]
            else:
                faces = list(current(db, p, grouping, '[]', limit, working))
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

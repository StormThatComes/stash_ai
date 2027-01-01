"""Dense, independently supported face cohorts on one immutable catalogue."""
from collections import defaultdict
from itertools import combinations

import numpy as np

from .inspection_runtime import check_cancelled


def threshold(config):
    return max(.125, config.data['clustering']['view_match_threshold'])


def nominations(groups, sources, config):
    """The unnormalised mean dot product equals the mean of all pair scores.

    Use it only to nominate distant rivals. Local rivals are always measured
    and every pair in a proposed component is measured again at full precision.
    """
    names = sorted(groups)
    means = []
    for name in names:
        check_cancelled()
        indices = [i for scan in sources[name].values() for i in scan]
        samples = np.asarray(groups[name].samples)[indices]
        means.append(samples.mean(axis=0, dtype=np.float64))
    floor = threshold(config) - 1e-6
    for i in range(0, len(names), 128):
        left = np.asarray(means[i:i+128])
        for j in range(i, len(names), 128):
            check_cancelled()
            scores = left @ np.asarray(means[j:j+128]).T
            for x, y in zip(*np.nonzero(scores >= floor)):
                if i+x < j+y:
                    a, b = names[i+x], names[j+y]
                    if sources[a].keys().isdisjoint(sources[b]):
                        yield a, b


def compatible(pair, config):
    face, grouping = config.data['recognition'], config.data['clustering']
    return (min(pair.support) >= max(2, face['min_merge_support'], grouping['view_min_support'])
            and pair.mean >= max(.04, config.data['sapiensid']['matching']['face_floor'])
            and pair.tail >= -.05 and pair.minimum >= -.15
            and pair.peak >= max(.15, threshold(config)))


def strong(pair, config):
    if not compatible(pair, config):
        return False
    face, grouping = config.data['recognition'], config.data['clustering']
    match = max(face['match_threshold'], grouping['cohesion_threshold'])
    margin = face['ambiguity_margin']
    if (pair.mean >= max(.15, threshold(config), match - min(.04, 2 * margin))
            and pair.tail >= .02 and pair.peak >= match + margin):
        return True
    if pair.mean < threshold(config) or pair.tail < 0:
        return False
    # A high peak must also have a positive tail or strong support in a
    # common scan. A single lookalike should not connect two local pairs.
    same_scene = (grouping['same_scene_match_bonus'] > 0 and
                  any(mean >= match - min(margin,.02) and min(counts) >= max(
                      2,grouping['same_scene_min_support'],face['min_merge_support'])
                      for mean,counts in pair.local))
    if same_scene:
        return pair.peak >= 2 * match - min(margin,.02)
    return pair.tail >= .02 and pair.peak >= 2 * match


def _needs_body(pair, config):
    """Only for a non-nominating pair already linked via redundant neighbours."""
    from dataclasses import replace
    return (-min(.075,config.data['clustering']['view_cohesion_threshold']) <= pair.tail < -.05
            and compatible(replace(pair, tail=-.05), config))


def _distant_views(pair, shared, config):
    """Test a single non-edge using both directions of the frozen face matrix."""
    face, grouping = config.data['recognition'], config.data['clustering']
    required = max(2, face['min_merge_support'], grouping['view_min_support'])
    margin = face['ambiguity_margin']
    floor = max(.04, config.data['sapiensid']['matching']['face_floor'])
    match = max(face['match_threshold'], grouping['cohesion_threshold'])
    return (shared >= 3 and min(pair.support) >= 4 * required
            and pair.mean >= floor - min(.01, margin / 2)
            and pair.minimum >= -.15 and pair.tail >= -min(.075, grouping['view_cohesion_threshold'])
            and pair.peak >= match + 2 * margin and pair.reciprocal >= threshold(config))


def standalone(pair, config):
    """Two large isolated banks need substantially stronger direct evidence."""
    f, g = config.data['recognition'], config.data['clustering']
    return (strong(pair, config) and min(pair.support) >= max(4, 2*f['min_merge_support'])
            and pair.mean >= max(.20, f['match_threshold'] + f['ambiguity_margin'])
            and pair.tail >= max(.075, g['view_cohesion_threshold']))


def _reach(graph, start, skip=None):
    seen, pending = set(), [start]
    while pending:
        owner = pending.pop()
        if owner == skip or owner in seen:
            continue
        seen.add(owner)
        pending.extend(graph[owner] - seen)
    return seen


def dense(graph, people):
    """A chain, two cliques sharing one face, and a single bridge all fail."""
    n = len(people)
    if n < 3 or n > 32 or 3 * sum(len(graph[p]) for p in people) < 2 * n * (n-1):
        return False
    if any(b not in graph[a] and not graph[a] & graph[b] for a,b in combinations(people,2)):
        return False
    return all(len(_reach(graph, people[1] if p == people[0] else people[0], skip=p)) == n-1
               for p in people)


def supported_extension(graph, people, verify):
    """At most one small leaf may query an independently dense component."""
    if verify is None or not 4 <= len(people) <= 32:
        return
    leaves = [p for p in people if len(graph[p]) == 1]
    if len(leaves) != 1:
        return
    leaf = leaves[0]
    core = [p for p in people if p != leaf]
    if not dense({p:graph[p] - {leaf} for p in core}, core):
        return
    target, = graph[leaf]
    return verify(leaf, target, core)


def compact_rival(pair, config):
    """Two sparse remote banks below the full match gate cannot bridge components."""
    face = config.data['recognition']
    match = max(face['match_threshold'], config.data['clustering']['cohesion_threshold'])
    return (not pair.local and max(pair.support) < 2 * max(2, face['min_merge_support'])
            and pair.mean < match and pair.peak < 2 * match)


def _local_challenge(pair, remote, config):
    """A narrowly contested local pair needs a separate body proof before commit."""
    from .scene_consensus import local_match
    face = config.data['recognition']
    margin = face['ambiguity_margin']
    required = max(2, face['min_merge_support'], config.data['clustering']['same_scene_min_support'])
    return (local_match(pair, config) and compact_rival(remote, config)
            and pair.mean >= threshold(config) and pair.tail >= .05
            and pair.peak >= max(remote.peak, face['match_threshold'] + 2 * margin)
            and len(pair.local) == 1 and pair.local[0][0] + margin >= remote.mean
            and min(pair.local[0][1]) >= max(3, required)
            and max(pair.local[0][1]) >= 4 * required)


def cohorts(pairs, measure, config, *, verify=None):
    """Unknown and physically incompatible pairs can never complete a cohort."""
    from .scene_consensus import local_match
    graph, rivals = defaultdict(set), defaultdict(list)
    for (a,b), pair in pairs.items():
        if pair is None:
            continue
        if pair.local or pair.mean >= threshold(config):
            rivals[a].append((pair.mean,b))
            rivals[b].append((pair.mean,a))
        if not compact_rival(pair, config) and (strong(pair, config) or local_match(pair, config)):
            graph[a].add(b)
            graph[b].add(a)
    seen = set()
    margin = max(1e-6, config.data['recognition']['ambiguity_margin'])
    for start in sorted(graph):
        if start in seen:
            continue
        people = sorted(_reach(graph,start))
        seen.update(people)
        extension = None
        if len(people) == 2:
            pair = pairs[tuple(people)]
            if not (local_match(pair,config) or standalone(pair,config)):
                continue
        elif not dense(graph,people):
            extension = supported_extension(graph, people, verify)
            if not extension:
                continue
        # Retain small remote banks as rivals even when they cannot nominate.
        challenges = [(p, r) for p in people for value,r in rivals[p] if r not in people
                      and max(v for v,q in rivals[p] if q in graph[p]) - value < margin]
        if challenges:
            if len(people) != 2 or len(challenges) != 1:
                continue
            remote = pairs[tuple(sorted(challenges[0]))]
            if not _local_challenge(pairs[tuple(people)], remote, config):
                continue
        links = []
        for a,b in combinations(people,2):
            pair = measure(a,b)
            if pair is None:
                break
            local = local_match(pair,config)
            needs_body = not local and not compatible(pair,config)
            distant = False
            support = None
            if needs_body and not extension:
                from .consensus_support import sparse_pair
                support = sparse_pair(pair, a, b, graph, people, pairs, config)
                if support:
                    needs_body = False
            if needs_body:
                if extension or b in graph[a] or any(l['needs_body'] for l in links):
                    break
                if not _needs_body(pair, config):
                    distant = _distant_views(pair, len(graph[a] & graph[b]), config)
                    if not distant:
                        break
            links.append(dict(people=[a,b], decisive=b in graph[a], local_match=local,
                              needs_body=needs_body, **vars(pair)))
            if support:
                links[-1]['sparse_support'] = support
            if distant:
                links[-1]['shared_neighbours'] = len(graph[a] & graph[b])
            if challenges:
                links[-1]['local_challenge'] = dict(rival=challenges[0][1], mean=remote.mean, peak=remote.peak)
            if extension and {a,b} == {extension['source'],extension['target']}:
                links[-1]['direct_local_support'] = extension
        else:
            yield tuple(people), links


def corroborated(links, bank, evidence, config):
    """Body anchors may refute even a dense face group. Never use attachments."""
    settings = config.data['sapiensid']
    floor = max(.10, settings['global_matching']['match_threshold'], settings['matching']['person_threshold'])
    confirmed = False
    reviewed = False
    for link in links:
        check_cancelled()
        a,b = link['people']
        local_body = (link.get('direct_local_support') or {}).get('require_local_body')
        challenge = link.get('local_challenge')
        required = link.get('needs_body') or local_body or challenge
        if a not in bank or b not in bank:
            if required:
                return False
            continue
        first, second = bank[a], bank[b]
        score = evidence.compare(first['refs'], second['refs'])
        mean, minimum = score
        if not mean >= floor:
            return False
        exception = None
        if not minimum >= -.05:
            from .consensus_support import MIN_DENSE_OWNERS, isolated_minimum
            if required or reviewed or len(links) < MIN_DENSE_OWNERS * (MIN_DENSE_OWNERS - 1) // 2:
                return False
            exception = isolated_minimum(link, first, second, score, evidence, config)
            if not exception:
                return False
            reviewed = True
            link['isolated_body_minimum'] = exception
        if required:
            # Even the weakest body comparison must clear the full person
            # gate. Never rescue a missing measurement, weak mean or new edge.
            strict_floor = max(settings['matching']['person_threshold'],
                               settings['global_matching']['cohesion_threshold'])
            if link.get('shared_neighbours') and min(first['support'], second['support']) < max(
                    2, settings['global_matching']['min_support']):
                return False
            if challenge:
                strict_floor = max(strict_floor, .10, settings['global_matching']['match_threshold'])
                minimum_support = max(2, settings['global_matching']['min_support'])
                if not challenge.get('scan') or any(
                        sum(r['scan'] == challenge['scan'] for r in side['refs']) < minimum_support
                        for side in (first, second)):
                    return False
            if local_body:
                strict_floor = max(strict_floor,.20,settings['global_matching']['match_threshold'])
                local_scan = link['direct_local_support']['scan']
                if not all(any(r['scan']==local_scan for r in side['refs']) for side in (first,second)):
                    return False
            if (mean < .20 or minimum < strict_floor or min(first['support'],second['support']) < 1
                    or max(first['support'],second['support']) < max(4,settings['global_matching']['min_support'])
                    or not first['cores'] or not second['cores']):
                return False
        for left in first['cores']:
            for right in second['cores']:
                if not left or not right:
                    return False
                average, low = evidence.compare(left, right)
                if not (average >= settings['global_matching']['match_threshold']
                        and (low >= -.05 or (exception and low >= minimum))):
                    return False
                if required and (low < strict_floor or average < .20):
                    return False
        link['body'] = dict(mean=float(mean), minimum=float(minimum))
        confirmed |= min(first['support'], second['support']) >= 2
    # Same-scene pairs can be verified without a usable body bank.
    return confirmed or all(link['local_match'] for link in links)

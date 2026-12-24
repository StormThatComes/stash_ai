"""Counterfactuals for report-fragmentation. No changes to the live catalogue."""
from dataclasses import replace
from itertools import product

from .clustering import Group, vector
from .database import encoded
from .fragmentation_records import obs, person
from .global_views import cohort_evidence
from .inspection_runtime import check_cancelled


def restrictions(labels, group=None):
    excluded = {i for x in labels.get('observation_exclusions', ())
                if group is None or x['group']==group for i in x['physical_sample']}
    for row in labels.get('physical_pairs', ()):
        if excluded.intersection(row.values()):
            excluded.update(row.values())
    return excluded, {(r['group'], r['scene']) for r in labels.get('scene_exclusions', ())}


def filtered(db, bank, focus, labels):
    """Rescore only retained samples. Use the nearest retained centre if the medoid was lost."""
    import numpy as np
    by_group = {group:restrictions(labels, group) for group in set(focus.values())}
    result = {}
    for owner, views in bank.items():
        removed, scenes = by_group[focus[owner]]
        result[owner] = []
        for v in views:
            check_cancelled()
            scene = dict(db.execute('SELECT o.id,s.scene FROM observations o JOIN scans s ON o.scan=s.id '
                                    'WHERE o.id IN (SELECT value FROM json_each(?))', (encoded(v.support),)))
            keep = [(i, sample) for i, sample in zip(v.support, v.examples, strict=True)
                    if obs(i) not in removed and (focus[owner], scene.get(i)) not in scenes]
            if not keep:
                continue
            if len(keep) == len(v.support):
                result[owner].append(v)
                continue
            ids, samples = zip(*keep)
            centre = np.mean(samples, axis=0)
            medoid = v.medoid if v.medoid in ids else max(keep, key=lambda pair: np.dot(pair[1], centre))[0]
            group = Group(owner, [samples[ids.index(medoid)]], True, (medoid,))
            result[owner].append(replace(v, group=group, medoid=medoid, examples=samples,
                                         support=ids, support_count=min(len(ids), v.support_count)))
    return result


def screen(db, config, bank, a, b):
    best = None
    for x, y in product(bank.get(a, ()), bank.get(b, ())):
        check_cancelled()
        p = cohort_evidence(db, x, y, config)
        rank = len(p['blockers']), -p['match_score'], p['medoids']
        if best is None or rank < best[0]:
            best = rank, dict(score=p['match_score'], minimum=p['minimum_cross_similarity'],
                support=p['support'], blockers=p['blockers'], medoids=list(map(obs, p['medoids'])))
    return best[1] if best else dict(blockers=['no_eligible_references'])


def conflicts(rows, labels, scenes):
    groups = {m['identity']: g['index'] for g in labels['groups'] for m in g['members']}
    split = {s['identity'] for s in labels.get('splits', ())}
    _, forbidden = restrictions(labels)
    evidence = {r['scene']: r['identities'] for r in scenes if 'identities' in r}
    limits = {r['scene']: r['maximum'] for r in labels.get('complete_cast', ())}
    for route, components in rows.items():
        projected = {s: set(evidence[s]) for s in limits.keys() & evidence.keys()}
        for i, component in enumerate(components):
            if component['outcome'] != 'merge':
                continue
            members = set(component['people'])
            included = {groups[p] for p in members if p in groups}
            warnings = []
            if len(included) > 1:
                warnings.append('cross_group')
            if members & split:
                warnings.append('split_member')
            if members - groups.keys():
                warnings.append('outside_goals')
            if any(g in included and members.intersection(evidence.get(s, {})) for g, s in forbidden):
                warnings.append('excluded_scene')
            if any(owner in members and group in included
                   for owner, group in labels.get('_excluded_owners', ())):
                warnings.append('excluded_sample_present')
            component['review_flags'] = warnings
            for scene, owners in projected.items():
                if members & owners:
                    owners.difference_update(members)
                    owners.add(('planned', i))
        yield route, [dict(scene=s, projected=len(owners), maximum=limits[s], over_limit=len(owners)>limits[s])
                      for s, owners in sorted(projected.items())]


def body_origin(db, record, owner, grouping):
    if record.get('inherited'):
        return 'historical'
    if record.get('body_links'):
        return 'scene_anchor_link' if record.get('scene_anchor_link') else 'body_link'
    from .reference_roles import strict_sql
    from .pose_policy import anchor_sql
    direct = db.execute("SELECT 1 FROM observations o JOIN members m ON m.observation=o.id "
        "WHERE m.person=? AND o.id=? AND "+strict_sql()+" AND "+anchor_sql('o',grouping),
        (owner,record['id'])).fetchone()
    return 'strict' if direct else 'historical'


def veto(db, sides, floor, budget, *, restrictions_by_side=None, match_threshold=None, owners=None):
    """Bound even a single massive veto. Count distinct scan/cue endpoints, not votes from aliases."""
    import numpy as np
    import json
    if not all(sides):
        return dict(complete=False,reason='missing_face',measured=False)
    if len(sides[0])*len(sides[1]) > budget:
        return dict(complete=False, reason='budget_or_missing')
    from .isolated_face_veto import Support
    from .independent_evidence import unit
    support = Support(match_threshold)
    # Bounded audit on the same stream of comparisons. No new vector reads.
    scene_links = any('scene_anchor_link' in side.values() for side in sides)
    corroboration = [[], []]
    from .scan_heads import predicate
    def rows(index):
        for i, origin in sides[index].items():
            r = db.execute('SELECT o.dimensions,o.embedding,o.scan,o.cue,o.seconds,o.quality,s.scene,'
                           's.status,o.rejected,m.person,('+predicate()+') AS active FROM observations o '
                           'JOIN scans s ON s.id=o.scan LEFT JOIN members m ON m.observation=o.id WHERE o.id=?', (i,)).fetchone()
            if r:
                if not r['embedding']:
                    continue
                keys = (('cue',r['scan'],r['cue']), ('time',r['scan'],r['seconds']), ('crop',unit(r)))
                witness = dict(id=obs(i), origin=origin, scene=r['scene'], cue=r['cue'])
                q = json.loads(r['quality'] or '{}')
                angle = q.get('pose_deviation')
                witness.update(shot=q.get('view_shot', (q.get('quality') or {}).get('view_shot')), pose=int(angle//15) if isinstance(angle,(float,int)) else None)
                if owners is not None:
                    witness['previous_owner'] = person(owners[index])
                    witness['source_state'] = ('inactive_scan' if not r['active'] or r['status']!='complete'
                        else 'missing_owner' if not r['person'] else 'different_owner' if r['person']!=owners[index]
                        else 'rejected' if r['rejected'] else 'current')
                    witness['current_owner'] = person(r['person'])
                yield vector(r), (r['scan'], r['cue']), witness, keys
    worst, count, seen = None, 0, (set(), set())
    from collections import Counter
    measured = 0
    worst_six = []
    remaining = dict(comparisons=0, violations=0, weakest=None)
    by_source = [Counter(),Counter()]
    shot_pairs, shot_failures = Counter(), Counter()
    distinct = [{},{}]
    shots = [set(),set()]
    def excluded(i, witness):
        if not restrictions_by_side:
            return False
        ids, scenes = restrictions_by_side[i]
        return witness['id'] in ids or witness['scene'] in scenes
    # Keep one smaller side resident. Bound memory independently of the comparison budget.
    if min(map(len, sides)) > 1024:
        return dict(complete=False, reason='witness_limit')
    flip = len(sides[0]) < len(sides[1])
    right = list(rows(0 if flip else 1))
    allowed = {b['id'] for _,_,b,_ in right if not excluded(1-int(flip),b)}
    for x, first, a, ax in rows(1 if flip else 0):
        keep = not excluded(int(flip),a)
        check_cancelled()
        for y, second, b, by in right:
            value = float(np.dot(x, y))
            measured += 1
            # A shot can occur in both banks. Remove its pair only once.
            for key in {(a['scene'], a['shot']), (b['scene'], b['shot'])}:
                if key[1] is not None:
                    shot_pairs[key] += 1
                    if value < floor:
                        shot_failures[key] += 1
            if value < floor:
                count += 1
                for side, endpoint, physical in ((int(flip),a,ax),(1-int(flip),b,by)):
                    key = physical[-1]
                    if key not in distinct[side]:
                        distinct[side][key] = endpoint
                        if endpoint['shot'] is not None:
                            shots[side].add((endpoint['scene'],endpoint['shot']))
                seen[int(flip)].add(first)
                seen[1-int(flip)].add(second)
                by_source[int(flip)][a['id']] += 1
                by_source[1-int(flip)][b['id']] += 1
            if len(worst_six)<6 or value < worst_six[-1]['score']:
                worst_six.append(dict(score=value, witnesses=[b, a] if flip else [a, b]))
                worst_six.sort(key=lambda v:v['score'])
                del worst_six[6:]
                worst = worst_six[0]
            if keep and b['id'] in allowed:
                if value >= floor:
                    support.add(value, (b,by) if flip else (a,ax), (a,ax) if flip else (b,by))
                    if (scene_links and match_threshold is not None and value >= match_threshold
                            and a['origin'] in ('strict','body_link') and b['origin'] in ('strict','body_link')
                            and set(ax).isdisjoint(by)):
                        for index, end, keys in ((int(flip),a,ax),(1-int(flip),b,by)):
                            saved = corroboration[index]
                            if len(saved) < 16 and end['shot'] is not None and all(
                                    set(keys).isdisjoint(prior) for _,prior in saved):
                                saved.append((end,keys))
                remaining['comparisons'] += 1
                remaining['violations'] += int(value < floor)
                if remaining['weakest'] is None or value < remaining['weakest']['score']:
                    remaining['weakest'] = dict(score=value, witnesses=[b,a] if flip else [a,b])
    complete = measured == len(sides[0])*len(sides[1])
    drops = []
    if complete and count:
        for i,w in enumerate(worst['witnesses']):
            drops.append(dict(side=i, excluded=w['id'], comparisons=measured-len(sides[1-i]),
                              violations=count-by_source[i][w['id']]))
            if match_threshold is not None:
                drops[-1]['retained_matches'] = support.retained(w['id'])
            if w['origin'] == 'scene_anchor_link' and not drops[-1]['violations']:
                # No vote from the veto shot itself, repeated cue or identical crop.
                # This certificate is diagnostic. Never lift a scene-only veto.
                key = (w['scene'],w['shot'])
                hits = sum((end['scene'],end['shot']) != key and
                           (end['scene'] != w['scene'] or w['shot'] is not None) and
                           stamps[-1] not in distinct[i] for end,stamps in corroboration[i])
                drops[-1]['scene_anchor_review'] = dict(independent_links=hits, retained=True,
                    status='corroborated' if hits else 'unconfirmed', capped=len(corroboration[i])==16)
    omitted = []
    if complete and count:
        for (scene, shot), failed in shot_failures.most_common(6):
            retained = measured - shot_pairs[scene, shot]
            omitted.append(dict(scene=scene, shot=shot, comparisons=retained,
                                violations=count-failed, assessable=bool(retained)))
    remaining['assessable'] = bool(complete and remaining['comparisons'])
    def distribution(group):
        counts = Counter((w['scene'],w['shot'],w['pose'],w['origin'],w.get('previous_owner'),
                          w.get('current_owner')) for w in group.values())
        return [dict(scene=s,shot=t,pose_bin=p,origin=o,previous_owner=old,current_owner=new,samples=n)
                for (s,t,p,o,old,new),n in counts.most_common(64)]
    return dict(complete=complete, measured=bool(measured), shot_conflicts=list(map(distribution,distinct)),
                distinct_violators=list(map(len,distinct)), shot_counts=list(map(len,shots)),
                repeated_independent_conflict=all(len(s)>=2 for s in shots) if complete else None,
                weakest=worst, lowest=worst_six, omit_endpoint=drops, omit_shot=omitted,
                after_exclusions=remaining, violation_rate=count/measured if measured else None,
                repeated_across_both_sides=all(len(s)>=2 for s in seen) if complete else None,
                comparisons=measured, violations=count, violating_cues=list(map(len, seen)))


def stage(proof):
    if proof.get('measurement'):
        return 'unmeasured'
    if proof.get('blockers'):
        return 'pair_blocked'
    if proof['planned_merge'] is None:
        return 'planner_disabled'
    if proof['planned_merge']:
        return 'planned'
    return 'component_blocked' if proof['shared_components'] else 'no_shared_component'

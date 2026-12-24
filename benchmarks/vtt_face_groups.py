"""Bounded review of pair coverage. Never returns an executable merge plan."""
from collections import defaultdict, Counter
from itertools import combinations


class Groups:
    def __init__(self):
        self.edges = defaultdict(dict)
        self.members = defaultdict(set)
        self.truncated = set()
        self.outliers = defaultdict(list)

    def add(self, item, trial, stable, physical):
        group = item['groups'][0]
        pair = tuple(sorted(item['people']))
        if len(self.members[group].union(pair)) > 64:
            self.truncated.add(group)
            return
        self.members[group].update(pair)
        # Missing competition and unresolved component guards remain blockers.
        reasons = set(trial.get('blocking', ()))
        if trial.get('competition') != ['supported'] * 2:
            reasons.add('competition_unconfirmed')
        if physical:
            reasons.add('physical_conflict')
        self.edges[group][pair] = stable and not physical, sorted(reasons)
        for route in ('body_global', 'hybrid'):
            record = item.get(route) or {}
            for row in record.get('single_veto_trials', ()):
                replay = row.get('frozen_replay') or {}
                veto = record.get('face_veto') or {}
                for w in (veto.get('weakest') or {}).get('witnesses', []):
                    if (w.get('origin') == 'body_link' and w.get('id') == row.get('excluded')
                            and w.get('source_state') == 'current'):
                        self.outliers[group,w['id']].append(dict(pair=pair, route=route,
                            scene=w.get('scene'), cue=w.get('cue'), violations=veto.get('violations'),
                            passes=bool(replay.get('passes')), blockers=replay.get('blockers', [])))

    def report(self, observations=(), searches=()):
        wanted = {k for g,k in self.outliers}
        origins, linked = {}, defaultdict(list)
        for row in observations:
            decision = row.get('decision') or {}
            if row['id'] in wanted:
                origins[row['id']] = dict(reason=decision.get('reason'),strict=row.get('strict_authority'))
            if row.get('face') in wanted and len(linked[row['face']])<8:
                linked[row['face']].append(dict(scene=row['scene'],cue=row['cue'],shot=row.get('view_shot'),
                    owner=row.get('member'), role=decision.get('role'), reason=decision.get('reason')))
        # Reorder only the bounded proposals produced by the real frozen subgroup generator.
        # The original decision and outsider margin remain authoritative.
        proposals = defaultdict(list)
        by_owner = {p:g for g,people in self.members.items() for p in people}
        for search in searches:
            for candidate in search.get('proposals',())[:128]:
                people = tuple(sorted(candidate.get('people',())))
                groups = {by_owner.get(p) for p in people}
                if len(groups)==1 and None not in groups and 2<=len(people)<=64:
                    proposals[next(iter(groups))].append((people,search.get('route'),candidate))
        result = []
        for g, edges in sorted(self.edges.items()):
            near = defaultdict(set)
            clear = defaultdict(set)
            blockers = Counter()
            for (a,b), (hit,reasons) in edges.items():
                if hit and not reasons:
                    clear[a].add(b)
                    clear[b].add(a)
                if hit:
                    blockers.update(reasons)
            for (a,b), (hit,_) in edges.items():
                if hit:
                    near[a].add(b)
                    near[b].add(a)
            # One deterministic complete subset per seed. No exponential enumeration.
            def subsets(graph):
                order = sorted(graph, key=lambda x: (-len(graph[x]), x))
                candidates = set()
                for seed in order:
                    group = [seed]
                    for member in order:
                        if all(member in graph[k] for k in group):
                            group.append(member)
                    candidates.add(tuple(sorted(group)))
                return sorted(candidates,key=lambda x:(-len(x),x))[:8]
            def inspect(group):
                return [dict(pair=pair, supported=hit, blockers=guards)
                        for pair in combinations(sorted(group), 2)
                        for hit,guards in [edges.get(pair, (False, ['unmeasured']))]]
            ranked = []
            for people,route,plan in proposals[g]:
                verified = inspect(people)
                hits = sum(r['supported'] for r in verified)
                guarded = any(r['blockers'] for r in verified)
                ranked.append(dict(people=people,route=route,checks=verified,
                    fraction=hits/len(verified),all_pairs_checked=not guarded and hits==len(verified),
                    original_outcome=plan.get('outcome'), selected=plan.get('selected',False),
                    nearest_rival=plan.get('nearest_rival'), execution=plan.get('execution_checks')))
            ranked.sort(key=lambda r:(not r['all_pairs_checked'],-r['fraction'],-len(r['people']),r['people']))
            result.append(dict(group=g, generator_review=ranked[:8], active=len(self.members[g]), truncated=g in self.truncated,
                supported_edges=sum(map(len,near.values()))//2,
                clear_edges=sum(map(len,clear.values()))//2, blockers=dict(blockers.most_common()),
                clear_subsets=[dict(people=q,checks=inspect(q)) for q in subsets(clear)],
                unsupported_pairs=[r for r in inspect(self.members[g]) if not r['supported']],
                complete_subsets=[dict(people=q, checks=inspect(q)) for q in
                                  subsets(near)],
                linked_vetoes=[dict(observation=k, authority=origins.get(k), body_links=linked[k], trials=trials)
                               for (index,k),trials in sorted(self.outliers.items()) if index==g]))
        return result

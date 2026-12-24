"""Bounded review of pair coverage. Never returns an executable merge plan."""
from collections import defaultdict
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

    def report(self, observations=()):
        wanted = {k for g,k in self.outliers}
        origins = {r['id']: dict(reason=(r.get('decision') or {}).get('reason'),
                   strict=r.get('strict_authority')) for r in observations if r['id'] in wanted}
        result = []
        for g, edges in sorted(self.edges.items()):
            near = defaultdict(set)
            for (a,b), (hit,_) in edges.items():
                if hit:
                    near[a].add(b)
                    near[b].add(a)
            # One deterministic complete subset per seed. No exponential enumeration.
            order = sorted(near, key=lambda x: (-len(near[x]), x))
            candidates = set()
            for seed in order:
                group = [seed]
                for member in order:
                    if all(member in near[k] for k in group):
                        group.append(member)
                candidates.add(tuple(sorted(group)))
            def inspect(group):
                return [dict(pair=pair, supported=hit, blockers=guards)
                        for pair in combinations(sorted(group), 2)
                        for hit,guards in [edges.get(pair, (False, ['unmeasured']))]]
            result.append(dict(group=g, active=len(self.members[g]), truncated=g in self.truncated,
                supported_edges=sum(map(len,near.values()))//2,
                unsupported_pairs=[r for r in inspect(near) if not r['supported']],
                complete_subsets=[dict(people=q, checks=inspect(q)) for q in
                                  sorted(candidates,key=lambda x:(-len(x),x))[:8]],
                linked_vetoes=[dict(observation=k, authority=origins.get(k), trials=trials)
                               for (index,k),trials in sorted(self.outliers.items()) if index==g]))
        return result

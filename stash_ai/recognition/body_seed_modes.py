"""Frozen complete-link body appearances of an already known face identity."""
from .body_numeric import body_similarity, pixel
from .body_plan_timing import timed


class QueryMode(list):
    """Short-lived view of one mode. Keep all remaining minimum-score vetoes."""
    def __init__(self, rows, settings):
        from .body_identity import independent
        super().__init__(rows)
        self.support = len(independent(self,settings))


class FrozenSeeds:
    @timed('body_bank_build')
    def __init__(self,seeds,scores,settings):
        self.seeds,self.scores,self.settings=seeds,scores,settings
        self.modes={}
        self.support={}
        self.digests={}
        threshold=max(settings['match_threshold'],settings['cohesion_threshold'])
        for person,rows in seeds.items():
            modes=[]
            for row in rows:
                if len(modes)==1 and scores.certifies(row,modes[0],threshold):
                    modes[0].append(row);continue
                compatible = []
                for index, mode in enumerate(modes):
                    mean, minimum = scores.compare([row],mode)
                    if minimum >= threshold:
                        compatible.append((minimum,mean,len(mode),-index))
                if compatible:
                    _,_,_,negative_index = max(compatible)
                    modes[-negative_index].append(row)
                else:
                    modes.append([row])
            self.modes[person]=modes
            from .body_identity import independent
            for mode in modes:
                self.support[id(mode)] = len(independent(mode,settings))
                self.digests[id(mode)] = {p for ref in mode if (p := pixel(ref))}

    def add_scene_anchors(self, additions, *, minimum=0):
        banks = {owner: [*self.seeds.get(owner,()), *extra] for owner, extra in additions.items()}
        expanded = FrozenSeeds(banks, self.scores, self.settings)
        self.seeds = {**self.seeds, **banks}
        for owner, extra in additions.items():
            local_ids = {row['id'] for row in extra}
            for mode in expanded.modes[owner]:
                if expanded.support[id(mode)]>=minimum and any(row['id'] in local_ids for row in mode):
                    # Also retain the original strict mode as a scoring option.
                    self.modes.setdefault(owner,[]).append(mode)
                    self.support[id(mode)] = expanded.support[id(mode)]
                    self.digests[id(mode)] = expanded.digests[id(mode)]

    @timed('body_bank_rank')
    def rank(self,row,guard):
        from .body_identity import copresent
        self.dependent_owners = set()
        self.best_modes = {}
        self.rival_modes = {}
        self.singleton_modes = {}
        settings=self.settings;ranked=[]
        digest = pixel(row)
        from .body_identity import independent
        # A filtered list is specific to this query. It must not be stored in
        # Scores.banks or self.support, both keyed by the address of a list.
        def support(mode):
            return self.support.get(id(mode), getattr(mode, "support", len(mode)))
        for person,modes in self.modes.items():
            allowed=not copresent([row],self.seeds[person]) and guard.allows(row,self.seeds[person],person)
            if not allowed:continue  # Certified contradiction is not an unknown rival.
            choices=[]
            for mode in modes:
                if digest and digest in self.digests[id(mode)]:
                    mode = QueryMode((ref for ref in mode if pixel(ref) != digest), settings)
                    if not mode:
                        continue
                    mean, minimum = self.scores.compare_query(row, mode)
                else:
                    mean,minimum=self.scores.compare([row],mode)
                good=(allowed and mean>=settings['match_threshold'] and minimum>=settings['cohesion_threshold']
                      and support(mode)>=settings['attach_min_support'])
                choices.append((mean,minimum,person,mode,good))
            if not choices:
                self.dependent_owners.add(person)
                continue
            valid=[c for c in choices if c[4]]
            chosen=max(valid or choices,key=lambda c:(c[0],c[1]))
            if not valid and len(choices)>1:
                from .body_identity import independent
                # Every contributing look must beat the eventual rival itself.
                refs=[r for mean,low,_,mode,_ in choices if low>=settings['match_threshold']
                      for r in mode if r.get('face_anchor') and r.get('face_person')==person]
                if len(refs)>=settings['attach_min_support']:
                    refs=independent(refs,settings)
                    if len(refs)>=settings['attach_min_support']:
                        low=min(body_similarity(self.scores,row,r) for r in refs)
                        # All selected looks must pass, including a weaker one
                        # that could otherwise be discarded to beat a rival.
                        admissible = low >= max(settings['match_threshold'], settings['cohesion_threshold'])
                        chosen = (low, low, person, refs, admissible)
            best = max(choices, key=lambda c: (c[0], c[1]))
            self.best_modes[person] = best[3]
            self.rival_modes[person] = dict(score=best[0], minimum=best[1],
                independent_support=support(best[3]), admissible=bool(best[4]),
                owner_admissible=bool(chosen[4]), copresent=False)
            if len(best[3]) == 1:
                self.singleton_modes[person] = (best[3][0], max(
                    (c[0] for c in choices if c is not best), default=-1.))
            ranked.append((*chosen,best[0]))
        return sorted(ranked,key=lambda c:(-c[0],c[2]))


    def rival_proof(self, proof, ranked):
        """Report a leave-one-mode-out score without changing the actual winner."""
        from .body_identity import quality
        rival = proof['rival']
        evidence = self.rival_modes[rival].copy()
        if rival in self.singleton_modes and proof['failed_checks'] == ['margin']:
            witness, alternate = self.singleton_modes[rival]
            q = quality(witness)
            runner = max([alternate] + [e[5] for e in ranked if e[2] not in (proof['query_owner'], rival)])
            delta = proof['score'] - runner
            evidence.update(witness=witness['id'], witness_cue=witness['cue'],
                            witness_quality={k:q[k] for k in ('width', 'height', 'keypoints', 'overlap',
                                                             'sharpness', 'detected_people') if k in q},
                            runner_without_mode=runner, margin_without_mode=delta,
                            would_pass_margin=delta >= proof['required_margin'])
        return evidence


def _physical_order(row):
    """IDs are only a last resort for physically indistinguishable records."""
    import json
    geometry = json.loads(row.get('geometry') or '{}')
    return (row['cue'], tuple(geometry.get('bounds') or ()), pixel(row) or '',
            row.get('geometry') or '', row['id'])


def paired_order(rows, settings, scores, guard):
    """Seed from reciprocal local neighbours before assigning isolated observations."""
    from .body_identity import anchor, independent
    rows = sorted(rows, key=_physical_order)
    candidates = [r for r in rows if anchor(r, settings)]
    nearest = {}
    floor = max(settings['match_threshold'], settings['cohesion_threshold'])
    start = 0
    for i, a in enumerate(candidates):
        # Co-present rivals cannot support a seed. Do not spend the eight
        # candidate slots on them or truncate the window according to UUID.
        while start < len(candidates) and candidates[start]['cue'] == a['cue']:
            start += 1
        for j in range(start, min(start + 8, len(candidates))):
            b = candidates[j]
            score = body_similarity(scores, a, b)
            if score < floor or not guard.allows(a, [b]) or not guard.allows(b, [a]):
                continue
            for x, y in ((i, j), (j, i)):
                key = (-score, y)
                if x not in nearest or key < nearest[x]:
                    nearest[x] = key
    paired = []
    for i, (negative, j) in nearest.items():
        if i < j and j in nearest and nearest[j][1] == i:
            if len(independent([candidates[i], candidates[j]], settings)) == 2:
                paired.append((negative, i, j))
    first = [candidates[k] for _, i, j in sorted(paired) for k in (i, j)]
    seeded = {r['id'] for r in first}
    return first + [r for r in rows if r['id'] not in seeded]

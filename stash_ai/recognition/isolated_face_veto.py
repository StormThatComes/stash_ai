"""Conservative, read-only simulation of a single face veto omission."""


class Support:
    """A bounded certificate of disjoint strong pairs, not an exhaustive matching."""
    def __init__(self, threshold):
        self.threshold = threshold
        self.pairs = []
        self.used = set()

    def add(self, score, first, second):
        if self.threshold is None or score < self.threshold or len(self.pairs) >= 3:
            return
        if any(w['origin'] not in ('strict','current_core') for w, _ in (first,second)):
            return
        keys = [k for _, stamps in (first,second) for k in stamps]
        if len(set(keys)) != len(keys) or self.used.intersection(keys):
            return
        self.used.update(keys)
        self.pairs.append(dict(score=score, witnesses=[first[0]['id'],second[0]['id']]))

    def retained(self, excluded):
        return [v for v in self.pairs if excluded not in v['witnesses']]


def simulate(route, proof, *, copresent=False, protected=False, control=False):
    """The live veto and all component decisions stay intact, including controls."""
    veto = proof.get('face_veto') or {}
    if not veto.get('complete') or not veto.get('violations'):
        return []
    trials = []
    for drop in veto['omit_endpoint']:
        if drop['violations'] or not drop['comparisons']:
            continue
        blockers = set(proof.get('blockers', ())) - {'face_contradiction'}
        blockers.update(proof.get('component_blockers', ()))
        if copresent or proof.get('cooccurring'):
            blockers.add('copresence')
        if protected:
            blockers.add('protected_identity')
        support = proof.get('support', ())
        if len(support)!=2 or min(support)<max(2,proof.get('min_support',2)):
            blockers.add('independent_body_support')
        if route=='body_global':
            if min(proof.get('match_margin',-1),proof.get('cohesion_margin',-1)) < 0:
                blockers.add('body_threshold')
        elif proof.get('body',{}).get('margin',-1)<0:
            blockers.add('body_threshold')
        witnesses = drop.get('retained_matches', [])
        if len(witnesses)<2:
            blockers.add('independent_face_support')
        would_pass = not blockers
        if control:
            blockers.add('different_group_control')
        trials.append(dict(passes_evidence_checks=would_pass, excluded=drop['excluded'],side=drop['side'], independent_matches=len(witnesses),
                           blockers=sorted(blockers), eligible_for_replay=not blockers,
                           requires_replay=['history_protection','current_mapping','competing_owners']))
    return trials

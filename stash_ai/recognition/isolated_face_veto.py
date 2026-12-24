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
        if drop.get('scene_anchor_review'):
            blockers.add('scene_anchor_link')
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


def competition(result, pair, row):
    """Project the strongest remaining competition without exporting owner IDs."""
    from .fragmentation_records import person
    measurement = result.get('veto_rivals')
    rivals = [(r['score'], p, r['rival']) for p in pair if (r := (measurement or {}).get(p))]
    info = dict(measured=measurement is not None and row['blockers'] == ['face_contradiction'],
                missing_sources=sum(len(side) for side in row.get('missing_original_cores', ())),
                recovered_sources=sum(len(side) for side in row.get('recovered_vetoes', ())),
                incomplete_history=bool(result.get('incomplete_reference_scenes')
                                        or result.get('incompatible_body_reference_scenes')))
    if rivals:
        score, owner, rival = max(rivals)
        info.update(score=score, owner=person(owner), rival=person(rival))
    return info


def replay(db, pair, candidate):
    """Counterfactual on frozen banks only. Never remove an actual guard or change a plan."""
    from .fragmentation_records import person
    from .identity_merges import canonical
    from .view_diagnostics import physical_overlap
    check = candidate['veto_review']
    mapping = [canonical(db, p) for p in pair]
    inside = candidate.get('score', candidate.get('body', {}).get('mean'))
    margin = candidate['ambiguity_margin']
    gap = inside - check['score'] if check['measured'] and inside is not None and 'score' in check else None
    blocked = set()
    if not check['measured'] or inside is None:
        blocked.add('competition_unmeasured')
    elif gap is not None and gap < margin:
        blocked.add('competing_owner')
    if check['missing_sources'] or check['incomplete_history']:
        blocked.add('incomplete_history')
    if list(pair) != mapping or len(set(mapping)) != 2:
        blocked.add('owner_redirected')
    if physical_overlap(db,pair) == 'distinct_or_unresolved':
        blocked.add('copresence')
    if any(db.execute("SELECT 1 FROM identity_merges WHERE (target=? OR source=?) AND status='pending' LIMIT 1",
                      (p,p)).fetchone() for p in pair):
        blocked.add('pending_history')
    check.update(current_mapping=list(map(person,mapping)), gap=gap, required_margin=margin)
    endpoints = candidate['face_veto']['weakest']['witnesses']
    for trial in candidate['single_veto_trials']:
        omitted = endpoints[trial['side']]
        reasons = blocked.union(trial['blockers'])
        state = omitted.get('source_state')
        if state != 'current':
            reasons.add('source_' + (state or 'unknown'))
        if omitted['origin'] == 'historical':
            reasons.add('historical_guard')
        # A current contradiction remains a live veto even when omitting it
        # would pass all simulated tests. No result authorizes publication.
        trial['frozen_replay'] = dict(blockers=sorted(reasons), passes=not reasons,
            source=state, current_contradiction=state=='current', diagnostic_only=True)

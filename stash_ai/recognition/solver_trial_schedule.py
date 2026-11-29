"""Schedule training and refinement trials against a shared replay budget."""
from dataclasses import dataclass

from .merge_report_policy import patched, proposal
from .merge_solver_domains import normalize


def schedule_scene_trials(config, plans, strict_policy, request, trials, search_limit, scene_trials,
                          summaries, failures, scores, ranking, finalists, feedback):
    from .scene_strategy_validation import training_profiles, tuning_profiles
    def scene_trial(label,parent,changes,phase):
        nonlocal trials
        changes = normalize(config,changes)
        if strict_policy and strict_policy.violations(patched(config, changes), record=True):
            return None
        patch = proposal(config,changes)
        if not patch['changes']:
            return 'baseline'
        if not plans.reserve(patch):
            return None
        name = f'trial-{trials}'
        trials += 1
        plans.register(name, patch, family='hybrid', phase=phase, parent=parent, strategy=label)
        return name
    request.independent = True
    for label,changes in training_profiles(config):
        if trials>=search_limit:
            break
        name = scene_trial(label,'baseline',changes,'scene_strategy')
        if name:
            scene_trials[label] = [name]
            if name!='baseline':
                yield name,patched(config,plans.changes_for(name))
    while any(n not in summaries and n not in failures for runs in scene_trials.values() for n in runs):
        yield None
    qualified = [(label,runs[0]) for label,runs in scene_trials.items() if runs[0] in scores]
    unique = {}
    for label,name in qualified:
        unique.setdefault(name,label)
    leaders = [(unique[name],name) for name in sorted(unique,key=ranking,reverse=True)[:2]]
    finalists.extend(label for label,_ in leaders)
    boundaries = {n: feedback.get(n,{}).get('scene_boundaries',()) for _,n in leaders}
    for label,parent,changes in tuning_profiles(config,[(k,n,plans.changes_for(n)) for k,n in leaders],boundaries):
        if trials>=search_limit:
            break
        name = scene_trial(label,parent,changes,'scene_refinement')
        if name and name!='baseline':
            scene_trials[label].append(name)
            yield name,patched(config,plans.changes_for(name))
    while any(n not in summaries and n not in failures for runs in scene_trials.values() for n in runs):
        yield None
    request.independent = False
    return trials


def admit_trial(config, namespace, changes, strict_policy, plans):
    from .scanning import scan_identity
    from .person_signal import same_contract
    try:
        changes = normalize(config, changes)
        if strict_policy:
            repairs = strict_policy.repairs(config, changes)
            if not repairs:
                return None
            changes = repairs[0]
    except ValueError:
        return None
    patch = proposal(config, changes)
    if not plans.reserve(patch):
        return None
    try:
        variant = patched(config, changes)
    except ValueError:
        return None
    if scan_identity(variant, namespace) != scan_identity(config, namespace) or not same_contract(config, variant):
        return None
    return patch, variant


@dataclass
class Exploration:
    config: object
    search: object
    bidirectional: object
    sampler: object
    plans: object
    scores: dict
    ranking: object
    feedback: dict
    summaries: dict
    options: dict
    sampled_for: int | None = None

    def next(self, trials, best, alternate_streak, exhausted):
        from .merge_solver_search import BASELINE_WARMUP, PERSON_PREFIX, cadence
        period = cadence(self.search.operators.get('tpe', {}), 5)
        due = trials % period == 0 if self.sampled_for is None else trials-self.sampled_for >= period
        if self.sampler and not exhausted and trials >= BASELINE_WARMUP and due:
            self.sampled_for = trials
            history = [(self.plans.changes_for(n), self.ranking(n)) for n in self.scores]
            active = self.feedback[best]['provenance']['active_parameters']
            changes = self.sampler.suggest(self.config, history, self.options, active, trials)
            family = 'hybrid' if any(k.startswith(PERSON_PREFIX) for k in changes) else 'face'
            return family, 'adaptive', best, 'tpe', changes
        if alternate_streak < 2 or exhausted:
            alternate = self.bidirectional.next(trials, self.feedback, solved=self.summaries[best]['fully_solved'],
                force=exhausted, interval=cadence(self.search.lanes.get('bidirectional', {}), 2))
            if alternate is not None:
                return alternate
        if exhausted:
            raise StopIteration
        return self.search.next()

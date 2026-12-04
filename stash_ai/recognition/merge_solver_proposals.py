"""Search proposals, their trial provenance and YAML baselines."""
from dataclasses import dataclass

from .config import digest, plain
from .merge_report_policy import parameter, proposal
from .merge_solver_constraints import coupled_refinement, crossovers, interaction_proposals
from .merge_solver_preflight import boundary_probes, ordered
from .merge_solver_search import PERSON_PREFIX, hybrid_neighbours, interleave, refinement, restart_probes, spread


@dataclass(slots=True)
class TrialPlan:
    patch: dict
    changes: dict
    family: str | None
    origin: dict
    transition: dict


class TrialPlans:
    def __init__(self, input_config, config, baseline_changes):
        self.input_config = input_config
        self.config = config
        self.baseline_changes = baseline_changes
        self._seen = set()
        self._previous = 'baseline'
        initial = [dict(parameter=key, previous=parameter(input_config.data, key), current=value)
                   for key, value in sorted(baseline_changes.items())]
        baseline = TrialPlan(patch=proposal(config, {}), changes={}, family=None, origin={},
                             transition=dict(previous_trial=None, changes_from_previous=initial))
        self.trials = {'baseline': baseline}

    def reserve(self, patch):
        """Mark a nonempty YAML patch as seen before submitting it for replay."""
        if not patch['changes']:
            return False
        key = digest(patch['yaml_patch'])
        if key in self._seen:
            return False
        self._seen.add(key)
        return True

    def release(self, patch):
        """Let later full-replay phases nominate an unexecuted preview again."""
        self._seen.discard(digest(patch['yaml_patch']))

    def changes_for(self, name):
        return self.trials[name].changes.copy()

    def difference(self, previous_name, changes):
        previous = self.trials[previous_name].changes
        delta = []
        for key in sorted(previous.keys() | changes.keys()):
            original = plain(parameter(self.config.data, key))
            before, after = previous.get(key, original), changes.get(key, original)
            if before != after:
                delta.append(dict(parameter=key, previous=before, current=after))
        return delta

    def register(self, name, patch, *, family, phase, parent, strategy):
        changes = {row['parameter']: row['proposed'] for row in patch['changes']}
        origin = dict(search_phase=phase, search_parent=parent, search_strategy=strategy)
        transition = dict(previous_trial=self._previous,
                          changes_from_previous=self.difference(self._previous, changes))
        plan = TrialPlan(patch, changes, family, origin, transition)
        self.trials[name] = plan
        self._previous = name
        return plan

    def input_patch(self, name):
        """Export against the user's YAML, including any initial support repairs."""
        if self.baseline_changes:
            return proposal(self.input_config, self.baseline_changes | self.changes_for(name))
        return self.trials[name].patch


def face_neighbours(config, changes, options):
    # Joint candidates avoid spending the entire budget on isolated threshold changes.
    def joint():
        for value in spread(options['recognition.match_threshold'],
                            changes.get('recognition.match_threshold', config.data['recognition']['match_threshold'])):
            candidate = dict(changes)
            grouping = config.data['clustering']
            candidate['recognition.match_threshold'] = value
            candidate['clustering.cohesion_threshold'] = min(value, grouping['cohesion_threshold'])
            if (changes.get('clustering.anchor_view_matching', grouping['anchor_view_matching'])
                    or grouping['view_prototypes_enabled']):
                candidate['clustering.view_match_threshold'] = value
                candidate['clustering.view_cohesion_threshold'] = min(value, grouping['view_cohesion_threshold'])
            yield candidate
    def coordinate(key, values):
        current = changes.get(key, parameter(config.data,key))
        for value in spread(values, current):
            candidate = dict(changes, **{key:value})
            if key == 'recognition.match_threshold':
                candidate['clustering.cohesion_threshold'] = min(value,
                    changes.get('clustering.cohesion_threshold', config.data['clustering']['cohesion_threshold']))
            yield candidate
    yield from interleave([joint(), interleave(coordinate(k,v) for k,v in options.items()
                                                if not k.startswith('sapiensid.'))])


def neighbours(config, changes, options, *, hybrid_changes=()):
    yield from interleave([hybrid_neighbours(config, changes, options, hybrid_changes),
                            face_neighbours(config, changes, options)])


def candidate_stream(config, search, feedback, options, screen, parent, changes, family, refine):
    """Lazily expand a beam parent with its retained feedback and active search lanes."""
    source = feedback[parent]
    if refine == 'restart':
        from .merge_solver_restarts import joint_probes
        peers = [c['changes'] for n, c in search._restart_parents().items() if n != parent]
        recipes = (changes | p['patch'] for p in source.get('mechanisms', {}).get('plans', ()))
        candidates = interleave((
            restart_probes(config, changes, options),
            joint_probes(config, changes, options | source['options']),
            crossovers(changes, peers), recipes,
        ))
        for candidate in screen(candidates, 'restart'):
            family = 'hybrid' if any(k.startswith(PERSON_PREFIX) for k in candidate) else 'face'
            yield family, 'restart_probe', candidate
        return
    if refine:
        candidates = interleave((refinement(config, changes, options),
                                 coupled_refinement(config, changes, options, source)))
        for candidate in candidates:
            hybrid_change = any(key.startswith(PERSON_PREFIX) and value != changes.get(key)
                                for key, value in candidate.items())
            yield 'hybrid' if hybrid_change else 'face', 'local_refinement', candidate
        return

    hinted = (changes | patch for patch in source['proposals'][family])
    directed = (('measured_blockers', p) for p in ordered(config, hinted, source))
    scoped_options = options | source['options']
    active = source['provenance']['active_parameters']
    scoped_options = dict(sorted(scoped_options.items(), key=lambda kv: (-active.get(kv[0], 0), kv[0])))
    candidates = (hybrid_neighbours(config, changes, scoped_options, source['hybrid_proposals'])
                  if family == 'hybrid' else face_neighbours(config, changes, scoped_options))
    probes = (('coordinate_probe', p) for p in screen(candidates, family))
    mixing = ()
    if parent != 'baseline':
        peers = [c['changes'] for n, c in search.beam.items() if n != parent]
        mixing = (('crossover', p) for p in crossovers(changes, peers))
    boundaries = (('boundary_probe', p) for p in ordered(config, boundary_probes(changes, scoped_options), source))
    interactions = (('learned_interaction', p) for p in interaction_proposals(config, changes, scoped_options, source))
    mechanisms = (('mechanism_plan', changes | item['patch'])
                  for item in source.get('mechanisms', {}).get('plans', ())
                  if any(k.startswith(PERSON_PREFIX) for k in item['patch']) == (family == 'hybrid'))
    yield from search.operations({
        'measured_blockers': directed, 'mechanism_plan': mechanisms, 'coordinate_probe': probes,
        'crossover': mixing, 'boundary_probe': boundaries, 'learned_interaction': interactions,
    })

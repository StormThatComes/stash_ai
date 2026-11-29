"""Coordinator-owned trial state shared by serial replay, the pool and checkpoint restore."""
from copy import deepcopy


class TrialSession:
    def __init__(self, plans, options, hybrid, changes, query, *, parallel):
        self.plans = plans
        self.options = options
        self.hybrid = hybrid
        self.changes = changes
        self.query = query
        self.parallel = parallel
        self.feedback = {}
        self.durations = {}
        self.failures = {}
        self.restored = set()
        self.retire = None
        self._rollback = None

    def snapshot(self):
        return deepcopy(dict(options=self.options, hybrid=self.hybrid, hybrid_changes=self.changes,
                             feedback=self.feedback))

    def restore_feedback(self, state):
        feedback = state['feedback']
        self._apply(state, dict(feedback['query'].get('sampling_visits', {})),
                    dict(feedback.get('targets', {}).get('priorities', {})))

    def start(self, name):
        if not self.parallel and self.plans.trials[name].origin.get('search_phase') == 'feasibility':
            self._rollback = self.snapshot(), deepcopy(self.query.visits), deepcopy(self.query.priorities)

    def fail(self, name, item):
        self.query.reset()
        if self._rollback is not None:
            state, visits, priorities = self._rollback
            # A probe can start before any diagnostic feedback has been collected.
            self._apply(state, visits, priorities)
        self.failures[name] = item

    def _apply(self, state, visits, priorities):
        for target, key in ((self.feedback, 'feedback'), (self.options, 'options'), (self.hybrid, 'hybrid')):
            target.clear()
            target.update(state[key])
        self.changes[:] = state['hybrid_changes']
        self.query.visits = visits
        self.query.priorities = priorities

    def restore_failure(self, name, item, state):
        self.failures[name] = item
        self.query.reset()
        self.query.visits = state['visits']
        self.query.priorities = state.get('priorities', self.query.priorities)

    def finish(self, name, item):
        self._rollback = None
        if not item.get('failed'):
            self.durations[name] = item['elapsed_seconds']
        if self.retire is not None:
            self.retire(name)

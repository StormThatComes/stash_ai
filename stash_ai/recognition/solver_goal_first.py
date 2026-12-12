"""Advisory goal replays and a bounded FIFO of postponed full trials."""
from collections import deque
from contextlib import ExitStack
from contextvars import copy_context
from typing import NamedTuple

from .config import digest
from .profiling import file_stage
from .resource_errors import ResourceLimit
from .solver_goal_panel import select


class Candidate(NamedTuple):
    patch: dict
    variant: object
    family: str
    phase: str
    parent: str
    strategy: str
    metadata: dict


class GoalFirst:
    # Bound speculative work and guarantee a turn for older configurations.

    def __init__(self, db, config, goals, scans, rivals, journal, progress):
        self.db, self.config, self.goals = db, config, goals
        self.scans, self.rivals = scans, rivals
        self.journal, self.progress = journal, progress
        execution = config.data['execution']
        self.initial_scenes = execution['solver_initial_scenes']
        self.maximum_scenes = execution['solver_maximum_scenes']
        self.window = execution['solver_defer_window']
        self.queue = deque()
        # Keep the panel's snapshot scope alive across previews without exposing
        # its database or fingerprint caches to a full replay.
        self.context, self.stack = copy_context(), ExitStack()
        self.panel = self.seed = self.baseline = None
        self.bypass = None
        self.panel_limit = self.initial_scenes
        self.info = dict(initial_scenes=self.initial_scenes, maximum_scenes=self.maximum_scenes,
                         defer_window=self.window, authority='proposal_order_only', scenes=[], local_replays=0,
                         restored_scores=0, deferred=0, revisited=0, released_after_solution=0, pending=0)

    def close(self):
        self.context.run(self.stack.close)

    def _select(self, baseline_status, maximum):
        return select(self.db, self.config, self.goals, self.scans, self.rivals, baseline_status, maximum)

    def _open(self, panel):
        from .replay_simulation import prepared_history
        self.stack.close()
        self.panel = panel
        self.info['scenes'] = [s['scene'] for s in panel.scans]
        keep = set(self.info['scenes'])
        scope, ns = self.goals['scope'], self.goals['namespace']
        hidden = [s for s, in self.db.execute('SELECT DISTINCT scene FROM scans WHERE scope=? AND namespace=?',
                                               (scope, ns)) if s not in keep]
        self.installation = self.db.execute("SELECT value FROM metadata WHERE key='installation'").fetchone()[0]
        self.seed = self.stack.enter_context(prepared_history(self.db, self.config, scope, ns, self.installation,
                                                              excluded_scenes=hidden))

    def _evaluate(self, settings):
        from .hybrid_query_observer import observe_queries
        from .rebuild import rebuild_selected
        from .solver_execution import current
        from .trial_evaluation import evaluate, settings_for_replay
        with observe_queries(None):
            trial = evaluate('goal-first', settings_for_replay(settings, current()), seed=self.seed,
                             source=None, scope=self.goals['scope'], namespace=self.goals['namespace'],
                             installation=self.installation, scans=self.panel.scans, observations=self.panel.observations,
                             rebuild=rebuild_selected)
        self.info['local_replays'] += 1
        return self.panel.scores(trial['predictions'])

    def _measure(self, settings, baseline_status, key):
        from .solver_progress import heartbeat
        with file_stage('Screen goal-first proposal'), heartbeat('goal-first', self.progress, 'Replay goal scenes'):
            if self.seed is None:
                panel = self._select(baseline_status, self.panel_limit)
                if panel is None and self.panel_limit < self.maximum_scenes:
                    self.panel_limit = self.maximum_scenes
                    panel = self._select(baseline_status, self.panel_limit)
                if panel is None:
                    self.bypass = 'insufficient_or_large_panel'
                    return None
                self._open(panel)
            scores = self._evaluate(settings)
            if key == 'baseline' and self.panel_limit < self.maximum_scenes:
                groups = baseline_status['groups']
                ambiguous = any(not g.get('identity_fully_merged', g['fully_merged']) and (s[0] or not s[-1])
                                for g, s in zip(groups, scores))
                ambiguous |= any(not g['satisfied'] and s[0] for g, s in
                                 zip(baseline_status.get('performer_splits', ()), scores[len(groups):]))
                if ambiguous:
                    self.panel_limit = self.maximum_scenes
                    expanded = self._select(baseline_status, self.panel_limit)
                    if expanded is not None and expanded.scans != self.panel.scans:
                        self._open(expanded)
                        scores = self._evaluate(settings)
            return scores

    def _scores(self, settings, key, baseline_status):
        saved = self.journal.document.setdefault('goal_first_scores', {}) if self.journal else {}
        if key in saved:
            self.info['restored_scores'] += 1
            entry = saved[key]
        else:
            try:
                scores = self._measure(settings, baseline_status, key)
            except ResourceLimit:
                self.stack.close()
                self.seed = None
                self.bypass = 'local_resource_limit'
                scores = None
            entry = dict(bypass=self.bypass, scores=scores)
            if key == 'baseline':
                entry.update(scenes=self.info['scenes'], panel_limit=self.panel_limit)
            if self.journal:
                self.journal.events.append(dict(kind='goal_first_score', key=key, entry=entry))
                saved[key] = entry
        if key == 'baseline':
            self.info['scenes'] = entry['scenes']
            self.panel_limit = entry['panel_limit']
        self.bypass = entry['bypass']
        if self.bypass:
            self.info['bypass'] = self.bypass
            return None
        return [tuple(row) for row in entry['scores']]

    def defer(self, candidate, trial_number, unresolved, baseline_status):
        if self.bypass:
            return False
        if self.baseline is None:
            self.baseline = self.context.run(self._scores, self.config, 'baseline', baseline_status)
        if self.bypass:
            return False
        key = digest(candidate.patch['yaml_patch'])
        scores = self.context.run(self._scores, candidate.variant, key, baseline_status)
        if scores is None:
            return False
        if any(active and (new[0] or new > old) for new, old, active in zip(scores, self.baseline, unresolved, strict=True)):
            candidate.metadata['goal_first_dispatch'] = 'local_progress'
            return False
        self.queue.append((trial_number, candidate))
        self.info['deferred'] += 1
        self.info['pending'] = len(self.queue)
        return True

    def due(self, trial_number):
        return bool(self.queue) and (len(self.queue) >= self.window or trial_number - self.queue[0][0] >= self.window)

    def revisit(self):
        _, candidate = self.queue.popleft()
        candidate.metadata['goal_first_dispatch'] = 'revisited'
        self.info['revisited'] += 1
        self.info['pending'] = len(self.queue)
        return candidate

    def release(self, plans):
        while self.queue:
            _, candidate = self.queue.popleft()
            plans.release(candidate.patch)
            self.info['released_after_solution'] += 1
        self.info['pending'] = 0

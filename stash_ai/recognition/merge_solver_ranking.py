"""Lexicographic preferences for completed production replays."""
from dataclasses import dataclass

from .merge_goals import objective
from .merge_solver_metrics import magnitude

# Beam scheduling weights an improvement by the index of its first changed
# tier. Partial trials historically start comparing goal metrics at index 12.
_PARTIAL_PREFIX = (False,) + (0,) * 11


@dataclass(frozen=True, slots=True)
class TrialScore:
    evidence: tuple
    winner_quality: tuple
    edit_preference: tuple[int, float]

    @classmethod
    def measure(cls, status, outside, changes, threshold_preference):
        coverage = status['assignment_coverage']
        outsiders = sum(group['outsider_observations'] for group in status['groups'])
        established_outsiders = outsiders - coverage['recovered_target_attachments']
        collateral = (-established_outsiders, -outside['coverage_lost'],
                      -outside['split_pairs'], -outside['newly_joined_pairs'])
        assignments = (-coverage['goal_fragments'], -coverage['unassigned'])
        goal_quality = objective(status)
        evidence = goal_quality + collateral + assignments
        solved = status['fully_solved']

        # Fully solved candidates prioritize collateral, then assignments, then
        # tighter thresholds. Partial candidates compare their goal quality first.
        if solved:
            continuity_score = ()
            if status.get('goal_policy',{}).get('name')=='identity':
                from .merge_goal_identity import continuity
                continuity_score = continuity(status)
            priorities = collateral + assignments + continuity_score + threshold_preference
            winner_quality = (True, *priorities, *goal_quality)
        else:
            winner_quality = _PARTIAL_PREFIX + evidence
        return cls(evidence, winner_quality, (-len(changes), -magnitude(changes)))

    @property
    def replay_key(self):
        return self.evidence + self.edit_preference

    def winner_key(self, stability):
        return (*self.winner_quality, stability, *self.edit_preference)

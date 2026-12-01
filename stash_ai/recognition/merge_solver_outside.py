"""Optional bounds on collateral partition changes relative to baseline replay."""

FIELDS = ('coverage_lost', 'split_pairs', 'newly_joined_pairs', 'new_outsider_observations')


def validate(limits):
    limits = {k: v for k, v in (limits or {}).items() if v is not None}
    if any(k not in FIELDS or type(v) is not int or v < 0 for k, v in limits.items()):
        raise ValueError('Outside limits must be nonnegative integer partition-change counts.')
    return limits


def apply(status, outside, baseline_status, limits):
    if not limits:
        return
    if 'new_outsider_observations' in limits and 'new_outsider_observations' not in outside:
        raise ValueError('New outsider limits require observation-level baseline differences.')
    values = outside
    violations = [dict(reason='outside_impact_limit', metric=k, actual=values[k], maximum=v)
                  for k, v in limits.items() if values[k] > v]
    status.update(outside_preserved=not violations, outside_limits=dict(limits), outside_violations=violations)
    status['admissible'] &= not violations
    status['fully_solved'] &= not violations


def outsiders(status, predicted, goal_ids):
    """Stable (goal set, observation) links, independent of destination UUIDs."""
    destinations={}
    for group in status['groups']:
        for person in group['resulting_identities']:
            destinations.setdefault(person,[]).append(group['index'])
    if not destinations:
        return set()
    rows = predicted.for_owners(destinations) if hasattr(predicted, 'for_owners') else predicted.items()
    return {(index,oid) for oid,person in rows if oid not in goal_ids and person is not None
            for index in destinations.get(person,())}


def _new_recipient_attachments(splits, predicted, baseline, retained, goal_ids):
    """Count outside observations moved to recipients, excluding restorations."""
    from .partition_delta import Predictions
    recipients = {owner for split in splits for owner in split['destination_performers']}
    if not recipients or predicted is baseline:
        return 0
    rows = predicted.changes.items() if isinstance(predicted, Predictions) else predicted.items()
    return sum(1 for oid, owner in rows if owner in recipients and oid not in goal_ids
               and owner != baseline.get(oid) and owner != retained.get(oid))


class ReplayBaseline:
    """Compare every completed trial with the same original assignment population."""

    def __init__(self, goal_ids, limits):
        self.goal_ids = goal_ids
        self.limits = limits
        self.predictions = None
        self._outsiders = None
        self._partition = None

    def capture(self, status, predicted):
        self.predictions = predicted
        self._partition = None
        if 'new_outsider_observations' in self.limits:
            self._outsiders = outsiders(status, predicted, self.goal_ids)

    def evaluate(self, status, predicted, baseline_status, *, retained=None):
        from .merge_solver_coverage import measure
        from .partition_delta import PartitionImpact, Predictions
        from .replay_simulation import impact
        from .solver_slot_index import Slots

        first = self.predictions is None
        if first:
            self.capture(status, predicted)
        if isinstance(predicted, (Predictions, Slots)):
            if self._partition is None:
                self._partition = PartitionImpact(self.predictions, self.predictions, self.goal_ids)
            changes = predicted.changes if isinstance(predicted, Predictions) else {}
            outside = self._partition.measure(changes)
        else:
            before = {oid: owner for oid, owner in self.predictions.items() if oid not in self.goal_ids}
            after = {oid: owner for oid, owner in predicted.items() if oid not in self.goal_ids}
            outside = impact(before, after)
        if self._outsiders is not None:
            added = 0 if first else len(outsiders(status, predicted, self.goal_ids) - self._outsiders)
            if not first and status.get('performer_splits'):
                added += _new_recipient_attachments(status['performer_splits'], predicted, self.predictions,
                    self.predictions if retained is None else retained, self.goal_ids)
            outside['new_outsider_observations'] = added
        apply(status, outside, baseline_status, self.limits)
        # Existing recipients of dissolved samples are expected destinations. Their
        # own observations and the number of such recipients are not merge collateral.
        status['assignment_coverage'] = measure(self.predictions, predicted, self.goal_ids, outside, status['groups'])
        return outside

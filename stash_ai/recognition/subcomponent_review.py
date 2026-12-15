"""Bounded evidence from the final replay, separate from the live merge vote."""
from collections import defaultdict
from itertools import combinations

from .database import encoded
from .identity_merges import canonical
from .profiling import count


def blocker(db, config, people, local, protected, mapping):
    if not people <= local:
        return 'external_owner'
    if people & protected:
        return 'protected_history'
    if not people <= mapping.keys():
        return 'missing_mapping'
    if len({mapping[p] for p in people}) != len(people):
        return 'shared_mapping'
    if config.data['sapiensid']['identities']['enabled']:
        from .view_diagnostics import physical_overlap
        if any(physical_overlap(db, pair) == 'distinct_or_unresolved'
               for pair in combinations(sorted(people), 2)):
            return 'body_copresence'


class Review:
    """One bounded summary per affected owner, written to one surviving candidate."""
    def __init__(self, db, mapping):
        self.db = db
        self.mapping = mapping
        self.records = defaultdict(list)

    def note(self, decision, reason, *, simulated=False):
        count(('subgroup_trial_' if simulated else 'subgroup_commit_') + reason)
        people = decision['people']
        for p in people:
            if len(self.records[p]) < 8:
                self.records[p].append(dict(reason=reason, simulated=simulated,
                    component=decision['component_context'], size=len(people), mapped=self.mapping.get(p)))

    def save(self):
        if not self.records:
            return
        # Prefer an observation belonging to the original owner. Merged owners
        # have already been redirected, so their successful merges have separate proofs.
        ids = self.db.execute('SELECT person, MIN(id) FROM candidates WHERE person IN '
                              '(SELECT value FROM json_each(?)) GROUP BY person', (encoded(sorted(self.records)),))
        updates = []
        for owner, cid in ids:
            root = canonical(self.db, owner)
            entries = [dict(r, current=self.mapping.get(root)) for r in self.records[owner]]
            updates.append((encoded(entries), cid))
        self.db.executemany("UPDATE candidates SET payload=json_set(payload,'$.final_view_review',json(?)) "
                            "WHERE id=?", updates)

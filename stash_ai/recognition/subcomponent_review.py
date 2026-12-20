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
        self.before = dict(mapping)
        self.records = defaultdict(list)
        self.totals = defaultdict(int)

    def note(self, decision, reason, *, simulated=False):
        count(('subgroup_trial_' if simulated else 'subgroup_commit_') + reason)
        people = decision['people']
        for p in people:
            self.totals[p] += 1
            entry = dict(reason=reason, simulated=simulated, component=decision['component_context'],
                         size=len(people), mapped=self.before.get(p))
            if decision.get('replay') == 'after_redirect':
                entry['replay'] = 'after_redirect'
                pair = decision.get('frozen_pair')
                if pair:
                    entry['frozen_pair'] = dict(pair, mapped=[self.before.get(k) for k in pair['owners']])
            if reason=='applied' or reason.startswith('recheck_'):
                self.records[p].insert(0,entry)
                del self.records[p][8:]
            elif len(self.records[p])<8:
                self.records[p].append(entry)

    def save(self):
        if not self.records:
            return
        # Redirected sources have no remaining candidate. Keep pre-merge labels
        # on the surviving owner, together with the actual final binding.
        groups = defaultdict(list)
        totals = defaultdict(int)
        for owner in sorted(self.records):
            root = canonical(self.db, owner)
            totals[root] += self.totals[owner]
            for record in self.records[owner]:
                groups[root].append(dict(record,current=self.mapping.get(root)))
        ids = self.db.execute('SELECT person, MIN(id) FROM candidates WHERE person IN '
                              '(SELECT value FROM json_each(?)) GROUP BY person', (encoded(sorted(groups)),))
        updates = []
        for owner,cid in ids:
            entries = sorted(groups[owner],key=lambda r:(r['reason']!='applied',
                not r['reason'].startswith('recheck_'),r['simulated']))
            from .view_review_details import coverage
            updates.append((encoded(entries[:8]), encoded(coverage(totals[owner],8)), cid))
        self.db.executemany("UPDATE candidates SET payload=json_set(payload,'$.final_view_review',json(?),'$.final_view_coverage',json(?)) "
                            "WHERE id=?", updates)

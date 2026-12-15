"""Count unresolved body-bank margin cases once per current observation."""
from collections import Counter, defaultdict


class BankRivals:
    def __init__(self, goals):
        self.groups = defaultdict(set)
        for group in goals['groups']:
            for member in group['members'] + group.get('excluded_members', []):
                if member.get('identity'):
                    self.groups[member['identity']].add(group['index'])
        self.excluded = {oid for item in goals['observation_exclusions']
                         for oid in item.get('physical_sample') or item.get('requested', [])}
        self.totals = Counter()
        self.by_relation = {key: Counter() for key in ('same_group', 'different_groups', 'unlabelled')}

    def observe(self, row):
        if row['kind'] != 'body' or row.get('member'):
            return
        decision = row.get('decision') or {}
        bank = 'ambiguous_or_insufficient_face_body_bank'
        terminal = decision.get('reason') == bank
        if terminal:
            proof = decision.get('measurements') or {}
        else:
            proof = next((p for p in reversed(decision.get('prior_attempts', ()))
                          if p.get('reason') == bank), {})
        if proof.get('failed_checks') != ['margin']:
            return
        left, right = (self.groups.get(proof.get(name), ()) for name in ('query_owner', 'rival'))
        relation = 'unlabelled'
        if len(left) == len(right) == 1:
            relation = 'same_group' if left == right else 'different_groups'
        details = proof.get('rival_evidence') or {}
        flags = ['observations', 'terminal' if terminal else 'prior']
        if details.get('independent_support') == 1:
            flags.append('single_reference')
            if details.get('witness') in self.excluded:
                flags.append('excluded_witness')
            if type(details.get('would_pass_margin')) is bool:
                flags.append('passes_without_mode' if details['would_pass_margin'] else 'blocked_without_mode')
            else:
                flags.append('unmeasured_without_mode')
        self.by_relation[relation].update(flags)
        self.totals.update(flags)

    def report(self):
        return dict(totals=dict(self.totals), by_relation={k:dict(v) for k,v in self.by_relation.items()})

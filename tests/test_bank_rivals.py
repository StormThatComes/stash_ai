from benchmarks.bank_rivals import BankRivals


def test_unresolved_bank_relations_are_audit_labels_only():
    goals = dict(groups=[dict(index=0, members=[dict(identity='a'), dict(identity='b')]),
                         dict(index=1, members=[dict(identity='c')])],
                 observation_exclusions=[dict(physical_sample=['sample'])])
    audit = BankRivals(goals)
    bank = 'ambiguous_or_insufficient_face_body_bank'
    proof = dict(reason=bank, query_owner='a', rival='b', failed_checks=['margin'],
                 rival_evidence=dict(independent_support=1))
    row = dict(kind='body', member=None, decision=dict(reason=bank, measurements=proof))
    audit.observe(row)
    other = dict(proof, rival='c', rival_evidence=dict(independent_support=1, witness='sample',
                                                     would_pass_margin=True))
    audit.observe(dict(row, decision=dict(prior_attempts=[proof, other])))
    audit.observe(dict(row, decision=dict(prior_attempts=[dict(proof, rival='missing')])))
    audit.observe(dict(row, member='a'))
    audit.observe(dict(row, decision=dict(prior_attempts=[proof, dict(proof, failed_checks=['minimum'])])))
    audit.observe(dict(row, decision=dict(reason=bank, measurements={}, prior_attempts=[proof])))
    output = audit.report()
    assert output['totals']['observations'] == 3
    assert output['totals']['terminal'] == 1 and output['totals']['prior'] == 2
    assert output['by_relation']['same_group']['unmeasured_without_mode'] == 1
    assert output['by_relation']['different_groups']['passes_without_mode'] == 1
    assert output['by_relation']['different_groups']['excluded_witness'] == 1
    assert output['by_relation']['unlabelled']['observations'] == 1

from dataclasses import replace
from types import SimpleNamespace

from benchmarks import recheck_global_evidence as replay
from stash_ai.recognition.config import defaults
from stash_ai.recognition.fragmentation_records import person, obs
from tests.test_recognition_hybrid_evidence import identity


def test_recheck_keeps_all_rivals_and_missing_sources_separate(monkeypatch):
    cfg = SimpleNamespace(data=defaults())
    people = ['a', 'b', 'c']
    bank = [identity('a'), identity('b'), replace(identity('c'), guard_missing=('o', 'u'))]
    monkeypatch.setattr('stash_ai.recognition.global_views._cooccurs', lambda *args: False)
    monkeypatch.setattr(replay.hybrid_evidence, 'catalogue', lambda *args: bank)
    monkeypatch.setattr(replay, 'protect', lambda db, scope, ns, report: report)
    monkeypatch.setattr(replay.hybrid_sources, 'review', lambda *args: dict(truncated=False, gaps={
        obs(k): dict(owner=person('c'), owner_relation=v) for k, v in [('o','different_owner'), ('u','unassigned')]}))
    body = dict(pairs=[dict(people=p, blockers=[]) for p in replay.combinations(people, 2)],
                decisions=[dict(people=people, outcome='merge')])
    monkeypatch.setattr(replay.body_global, 'report', lambda *args: body)
    def trial():
        return replay.sensitivity(None, cfg, 's', 'n', [list(map(person, people))], set(), {})['arms']
    result = trial()
    for arm in ('control', 'different_owner', 'unassigned'):
        assert not result[arm]['components'][0]['complete']
    assert result['both']['components'][0]['complete'] and not result['both']['review_only']
    assert bank[-1].guard_missing == ('o', 'u')
    bank.append(replace(identity('d'), independent=()))
    assert not trial()['both']['components'][0]['complete']


def test_control_edges_and_copresence_block_review():
    pair = sorted(map(person, 'ab'))
    decision = [dict(people=['a','b'], outcome='merge')]
    body = dict(decisions=decision, pairs=[dict(people=['a','b'], blockers=[])])
    hybrid = dict(decisions=decision, pairs=[dict(left='a', right='b', blockers=[], cooccurring=True)])
    result = replay.assess(pair, body, hybrid, {tuple(pair)}, set())
    assert result['new_controls'] and result['pairs'][0]['blockers'] == ['copresence']
    assert not result['complete']

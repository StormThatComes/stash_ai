from stash_ai.recognition.view_plan_review import alternatives


def test_recheck_all_outsiders_before_nonoverlap():
    first = dict(people=('a','b'),outcome='blocked',blocker='competing_view',
                 confirmed_competitor=dict(rival='outside'))
    second = dict(first,people=('b','c'),confirmed_competitor=None)
    third = dict(second,people=('d','e'),blocker='incomplete_strong_component')
    result = alternatives([first,second,third])
    assert not result['a','b']['eligible'] and result['a','b']['rival'] != 'outside'
    assert result['b','c']['selected']
    assert not result['d','e']['eligible']
    assert second['outcome']=='blocked'


def test_final_replay_guards_and_bounded_redacted_decisions():
    from types import SimpleNamespace
    import sqlite3
    import json
    from stash_ai.recognition.subcomponent_review import Review, blocker
    from stash_ai.recognition.fragmentation_records import decision
    config = SimpleNamespace(data={'sapiensid':{'identities':{'enabled':False}}})
    people = {'a','b'}
    mapping = dict(a='private-first', b='private-second')
    def blocked(protected, mapped=mapping):
        return blocker(None, config, people, people, protected, mapped)
    assert blocked(set()) is None
    assert blocked({'a'}) == 'protected_history'
    assert blocked(set(), dict(a='one')) == 'missing_mapping'
    assert blocked(set(), dict(a='one', b='one')) == 'shared_mapping'

    db = sqlite3.connect(':memory:')
    db.executescript("""
        CREATE TABLE identity_merges(source TEXT, target TEXT);
        CREATE TABLE candidates(id TEXT PRIMARY KEY, person TEXT, payload TEXT);
        INSERT INTO candidates VALUES ('1','a','{"reason":"candidate_group"}'), ('2','a','{}');
    """)
    review = Review(db, mapping)
    for _ in range(10):
        review.note(dict(people=('a','b'),component_context='test'), 'protected_history', simulated=True)
    review.save()
    payload = json.loads(db.execute("SELECT payload FROM candidates WHERE id='1'").fetchone()[0])
    assert db.execute("SELECT payload FROM candidates WHERE id='2'").fetchone()[0] == '{}'
    projected = decision(dict(status='accepted',policy='p',decision_owner='a'), payload, 'p', body=False)
    assert len(projected['final_view_review']) == 8
    assert projected['final_view_review'][0]['simulated']
    assert 'private-first' not in json.dumps(projected)
    db.close()

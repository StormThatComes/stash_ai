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

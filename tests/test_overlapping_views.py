from itertools import combinations
from benchmarks.overlapping_views import analyze, largest


def test_overlap_retains_body_veto_and_does_not_close_missing_edge():
    good = dict(confirmed_views=dict(stage='component_blocked', blockers=[], component_blockers=['rival']))
    rows = {p:good for p in combinations('abcd', 2)}
    rows['a','b'] = dict(good, body_global=dict(blockers=['face_contradiction']))
    rows['c','d'] = dict(confirmed_views=dict(stage='pair_blocked', blockers=['low_mean']))
    record = analyze('abcd', rows)
    assert record['count'] == 2 and record['common'] == ['a','b']
    assert record['common_body_blockers'] == {'face_contradiction':1}
    del rows['c','d']
    assert analyze('abcd', rows)['status'] == 'incomplete_graph'
    assert largest({'a':{'b'}, 'b':{'a'}}, budget=1) == dict(status='search_limit')

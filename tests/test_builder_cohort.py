from collections import defaultdict

from benchmarks.builder_cohort import audit


def compare(groups, owners):
    def row(i, group, owner):
        return dict(id=str(i), group=group, member=owner, kind='body', scene='s', cue=i)
    pairs = [(row(i, a, x), row(i, b, y)) for i, ((a, b), (x, y))
             in enumerate(zip(groups, owners, strict=True))]
    old, new = zip(*pairs)
    old[0]['probe'] = dict(full={'owner': 'a'}, masked={'owner': 'a'})
    return audit(pairs, {0: old}, {1: new}, defaultdict(set))


def test_renumbering_and_pair_churn():
    result = compare([(1, 0)] * 4 + [(1, 5)], zip('aabbc', 'xyxyz'))
    fixed = result['fixed']
    assert fixed['before_excess'] == fixed['after_excess'] == 1
    assert fixed['before_pairs'] == fixed['after_pairs'] == 2
    assert fixed['retained_pairs'] == 0 and fixed['possible_pairs'] == 6
    assert result['group_changes'][0]['cue'] == 4
    assert result['owner_probe']['before']['agree'] == 1
    assert result['owner_probe']['after']['missing'] == 5
    assert result['owner_probe']['after']['agree'] == 0


def test_ties_collisions_and_unknown_review_groups_are_not_moves():
    for destinations in ([(1, 3), (1, 4)], [(1, 3), (2, 3)]):
        result = compare(destinations + [(3, None)], zip('abc', 'xyz'))
        assert result['fixed']['samples'] == 0
        assert result['group_changes'] == []
        assert result['omitted'] == {'ambiguous_group_mapping': 2, 'unreviewed_group': 1}

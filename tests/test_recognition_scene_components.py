from stash_ai.recognition.threshold_tuning import component_split
from stash_ai.recognition.evaluation import compare_identity_runs


def test_transitive_split_and_permutation():
    labels=dict(a='a', b='a', c='b', d='b', e='c', f='d', g='e')
    scenes=dict(a='1', b='2', c='2', d='3', e='3', f='4', g='5')
    left,right,n=component_split(labels,scenes)
    assert n==3 and len(left)==5
    assert {scenes[k] for k in left}.isdisjoint(scenes[k] for k in right)
    assert set(left.values()).isdisjoint(right.values())
    assert (left,right,n)==component_split(dict(reversed(list(labels.items()))),scenes)


def test_same_partition_on_intersection_is_not_equivalence():
    rows=[dict(observation=str(i),scene='1',truth='t') for i in range(46)]
    pair=compare_identity_runs(rows,{'a':{str(i):'x' for i in range(46)},'b':{'0':'y'}})['comparisons'][0]
    assert pair['equivalent_on_common'] and not pair['equivalent']
    assert (pair['left_only'],pair['right_only'],pair['same_universe'])==(45,0,False)

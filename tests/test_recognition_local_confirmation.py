from types import SimpleNamespace
import numpy as np
import pytest
from stash_ai.recognition.local_confirmation import alternate, final_pairs, attach


def test_repeated_returns_stay_in_one_shot():
    a,b = [[dict(cue=c) for c in seq] for seq in ((1,3),(0,2,4))]
    assert alternate(a,b,())
    assert not alternate(a,b,(2,))


@pytest.mark.parametrize('same,duplicate,score,expected',[(False,False,.93,True),(True,False,.93,False),
    (False,True,.99,False),(False,False,.45,False)])
def test_two_aliases_need_distinct_voters(same,duplicate,score,expected):
    config = SimpleNamespace(data=dict(clustering=dict(max_reference_bytes=10**6,view_cohesion_threshold=.8,
        view_match_threshold=.9), recognition=dict(match_threshold=.85)))
    rows = [dict(id=str(i),person='p',scan='s',seconds=0 if duplicate else i,quality='{}',dimensions=2,
        embedding=np.array(v,dtype='<f4').tobytes()) for i,v in enumerate(([1.,0.],[score,(1-score**2)**.5]))]
    supported,proof = set(),{}
    final_pairs(lambda:rows,supported,proof,{'p':2},config,{'0':['a'],'1':['a' if same else 'b']})
    assert supported == ({'0','1'} if expected else set())
    assert proof['0']['mutual_score']==pytest.approx(score)


def test_tiny_core_becomes_query_only():
    settings = dict(tracklet_matching=True, min_support=3, attach_min_support=2, min_appearance_distance=0,
                    match_threshold=.9, cohesion_threshold=.8, ambiguity_margin=.05)
    def row(i):
        return dict(id=str(i), scan='s',cue=i,seconds=i,quality='{}',face_anchor=i%2==0,
                    face_person=None if i%2 else 'stable')
    seeds = {'stable':list(map(row, (0,2,4)))}
    group = list(map(row,(1,3)))
    decisions = {r['id']:dict(person='small',reason='body_scene_core',role='anchor',status='provisional') for r in group}
    scores = SimpleNamespace(compare=lambda *a:(.96,.95), certifies=lambda *a:True)
    attach([group],seeds,decisions,settings,scores,SimpleNamespace(allows=lambda *a:True),())
    assert all(d['role']=='auxiliary' and d['person']=='stable' for d in decisions.values())
    assert len(seeds['stable'])==3

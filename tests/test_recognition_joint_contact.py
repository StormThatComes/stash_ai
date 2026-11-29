import numpy as np
from stash_ai.recognition.mask_candidates import Candidate, resolve_options
from stash_ai.recognition.joint_limbs import settle
from stash_ai.recognition.mask_uncertainty import boundary_fraction


def candidate(lo,hi):
    return Candidate(np.packbits(np.ones((4,hi-lo),bool)),(lo,0,hi,4),4*(hi-lo),
                     [lo,0,hi,4],np.array([0]))


def test_three_person_mask_group_and_budget_abstention():
    chosen={i:candidate(0,12) for i in range(3)}
    options={i:[candidate(i*4,i*4+4)] for i in range(3)}
    evidence=[np.empty((0,2))]*3
    assert resolve_options(chosen,options,evidence,maximum=1)=={0,1,2}
    assert not resolve_options(chosen,options,evidence)


def test_unmeasured_parents_do_not_decide_shared_endpoint():
    xy=np.full((2,17,2),-1.); score=np.zeros((2,17))
    xy[:,9]=[40,40]; xy[0,7]=[10,10]; xy[1,7]=[70,10]; score[:,9]=.9
    prob=dict(presence=score.copy(),visibility=score.copy()); records=[{},{}]
    settle((xy,score,prob),[[0,0,100,100]]*2,records,dict(min_keypoint_score=.5))
    assert not score[:,9].any()
    assert all(r['joint_ownership_withheld']==[9] for r in records)


def test_thin_mask_has_more_boundary_uncertainty():
    solid=np.ones((20,20),bool)
    thin=np.zeros_like(solid); thin[:,9:11]=True
    assert boundary_fraction(thin)>boundary_fraction(solid)


def test_limb_ownership_is_invariant_to_unequal_box_order():
    original=np.full((2,17,2),-1.); confidence=np.zeros((2,17))
    original[:,9]=[[40,40],[44,40]]; original[:,7]=[[10,10],[70,10]]; confidence[:,9]=.9
    boxes=[[0,0,200,200],[0,0,50,50]]; outputs=[]
    for order in ([0,1],[1,0]):
        xy=original[order].copy(); scores=confidence[order].copy()
        prob=dict(presence=scores.copy(),visibility=scores.copy()); records=[{},{}]
        settle((xy,scores,prob),[boxes[i] for i in order],records,dict(min_keypoint_score=.5))
        outputs.append(xy[np.argsort(order)])
    np.testing.assert_array_equal(*outputs)


def test_independent_contact_components_do_not_multiply_combination_budget():
    chosen={i:candidate((i//2)*20,(i//2)*20+12) for i in range(8)}
    options={i:[candidate((i//2)*20+(i%2)*6,(i//2)*20+(i%2)*6+4)] for i in range(8)}
    assert not resolve_options(chosen,options,[np.empty((0,2))]*8,maximum=4)


def test_decoded_candidate_cache_is_bounded_and_immutable():
    from stash_ai.recognition.mask_candidates import decoded_masks
    a,b=candidate(0,4),candidate(4,8)
    with decoded_masks(16):
        first=a.crop()
        assert a.crop() is first and not first.flags.writeable
        b.crop()
        assert a.crop() is not first


def test_large_component_explores_single_substitutions_within_budget():
    # The option domains interact even though only one local winner conflicts.
    selected = {i: candidate(i*4, i*4+4) for i in range(9)}
    selected[1] = candidate(0, 4)
    options = {i: [candidate(0, 36)] for i in selected}
    options[1].append(candidate(4, 8))
    assert not resolve_options(selected, options, [np.empty((0, 2))]*9, maximum=16)
    assert selected[1].extent == (4, 0, 8, 4)

import pytest
import numpy as np
from stash_ai.recognition.joint_claims import partial
from stash_ai.recognition.claim_components import assignment
from stash_ai.recognition.gallery_trials import compare
from stash_ai.recognition.track_assignment import compare_links
from stash_ai.recognition.sapiensid_inference import SapiensIDV1Encoder


def distinct(i,a,j,b):
    return a[0] is None or b[0] is None or a[0]!=b[0]


@pytest.mark.parametrize('n',range(2,7))
def test_exact_abstention_and_rivals(n):
    rng=np.random.default_rng(42)
    for _ in range(4):
        d=[[(str(j),float(x),0.) for j,x in enumerate(rng.uniform(.36,1,n))] for i in range(n)]
        assert assignment(d,.36,.025)==partial(d,distinct,.36,.025,maximum=200000)
    d=[[(j,.9 if i==j else .5,0.) for j in range(n)] for i in range(n)]
    assert len(partial(d,distinct,.36,.03))==n
    assert not partial(d,distinct,.36,.03,maximum=1)


def test_partial_budget_separation_and_ambiguity():
    d=[[(j,.7,0.) for j in range(6)] for i in range(6)]
    trace={}
    assert not partial(d,distinct,.36,.03,diagnostics=trace)
    assert trace['status']=='ambiguous'
    assert not partial(d,lambda *a:False,.36,.03,diagnostics=trace)
    assert trace['status']=='budget_exhausted'
    assert len(partial([[(i,.8,0.)] for i in range(14)],distinct,.36,.03,diagnostics=trace))==14
    assert trace['components']==14


def test_predicted_links_stop_at_cuts_and_rivals():
    frames=[{k:dict(scores=s,pose=i,view_shot=int(i>2),geometry={'bounds':[0,0,10,10]})}
            for i,(k,s) in enumerate(zip('abcd',[{'x':.9,'y':.2},{'x':.6,'y':.58},{'x':.4,'y':.9},{'x':.3,'y':.8}]))]
    result=compare(frames,[('a','b',True),('b','c',True),('c','d',True)],.5,.1,truth=dict(a='x',b='x',c='y',d='y'))
    assert result['history']==dict(a=['a'],b=['a','b'],c=['c'],d=['d'])
    assert result['pooled_metrics']['correct']==4
    physical={i:{'bounds':[0,0,10,10]} for i in range(3)}
    assert compare_links({(0,2):.7,(1,2):.8},physical,.4,.03)['without_disputed']==[]


def test_batch_probe_does_not_read_cache():
    class Fake:
        max_batch_size=4
        def _embed_prepared(self,b):
            return [[0.,1.] if len(b)>1 else [1.,0.] for v in b]
    reports=SapiensIDV1Encoder.audit_batch(Fake(),[0,1,2],gallery=[[1.,0.]],threshold=.5)
    assert len(reports)==6 and reports[-1]['threshold_crossings']==3


def test_unresolved_component_does_not_consume_a_disjoint_certain_claim():
    dense = [[('a',.9,.2),('b',.8,.2),('c',.7,.1)] for _ in range(7)]
    domains = dense + [[('other',.9,.1)]]
    def compatible(i,a,j,b):
        if j==7:
            return True
        return a[0]==b[0]
    trace = {}
    assert partial(domains,compatible,.4,.03,diagnostics=trace)==[(7,domains[-1][0])]
    assert trace['status']=='partial_budget' and trace['exhausted_components']==1


def test_open_set_recomputes_votes_and_counts_unpaired_queries():
    frames = [{k:dict(scores=s, pose=i, view_shot=0, geometry={'bounds':[0,0,10,10]})}
              for i,(k,s) in enumerate(zip('abc',[{'x':.9,'y':.8},{'x':.9,'y':.3},{'y':.9}]))]
    result = compare(frames, [], .5, .05, truth=dict.fromkeys('abc','x'), open_set=True)
    paired = result['open_set']
    assert paired['paired_queries']==2 and paired['unpaired_queries']==1
    assert paired['outcomes']['pooled']=={'correct/false_accept':1,'correct/abstain':1}
    assert result['single_metrics']['switches']==1 and result['single_metrics']['linked_switches']==0
    frames[0]['a']['scores']={'x':.51,'y':.49}
    assert compare(frames,[],.5,.05)['single'].get('a') is None
    with pytest.raises(ValueError):
        compare(frames,[],.5,.05,open_set=True)


def test_same_position_neighbour_control_and_identity_changes():
    class Fake:
        max_batch_size=4
        def _embed_prepared(self,b):
            return [[0.,1.] if 9 in b else [1.,0.] for v in b]
    reports=SapiensIDV1Encoder.audit_batch(Fake(),[0,1,2],gallery=np.eye(2),threshold=.5,replacements={1:9})
    opposite=[r for r in reports if r['experiment']=='neighbour']
    assert len(opposite)==4 and sum(r['compared'] for r in opposite)==6
    assert all(r['decision_changes']==r['compared'] for r in opposite)
    assert not any(r['changed'] for r in reports if r['experiment']=='repeat')


def test_neighbour_audit_repeats_rng_without_polluting_live_inference():
    torch = pytest.importorskip('torch')
    class Stochastic(torch.nn.Module):
        def forward(self, images, *, ldmks, foreground_masks):
            values = torch.rand((len(images),4096))
            values[:,0] += images[:,0,0,0].sum()
            return values
    model = SapiensIDV1Encoder(Stochastic(), None, device='cpu', cache_contract='test')
    def item(color):
        return torch.full((1,3,384,384), color), torch.ones((1,22,2)), torch.ones((1,384,384), dtype=torch.bool)
    try:
        before = torch.get_rng_state().clone()
        result = model.audit_batch([item(0.),item(1.)], replacements={0:item(.5)})
        assert torch.equal(before,torch.get_rng_state())
        assert [r['changed'] for r in result if r['experiment']=='neighbour'] == [1,1]
        assert [r['changed'] for r in result if r['experiment']=='repeat'] == [0,0]
    finally:
        model.close()

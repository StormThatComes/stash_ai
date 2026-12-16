from types import SimpleNamespace
import json
import numpy as np
from stash_ai.recognition import owner_probe as audit


def test_counterfactual_compares_only_other_cues_and_distinct_crops():
    def row(id, cue, vector, domain):
        return dict(id=id,cue=cue,_vector=np.array(vector,dtype='<f4'),embedding_foreground=domain)
    q = row('q',1,[1,0],'full')
    a = row('a',2,[1,0],'full')
    b = row('b',2,[0,1],'masked')
    f = SimpleNamespace(settings={'mixed_mask_score_penalty':.02},modes={'Alice':[[q,a]],'Bob':[[b]]})
    result = audit.challenge(q,b['_vector'].tobytes(),f)
    assert result['status']=='changed' and result['masked']['owner']=='Bob'
    assert result['full']['margin']==1.02 and 'Alice' not in json.dumps(audit.export(result))
    f.modes.pop('Bob')
    assert audit.challenge(q,b['_vector'].tobytes(),f)['masked']['rival'] is None
    f.modes={'Alice':[[q]]}
    assert audit.challenge(q,b['_vector'].tobytes(),f)['status']=='no_references'


def test_vectors_expire_with_run_and_require_exact_input():
    v = np.ones(4096, dtype='<f4')
    config=SimpleNamespace(data=dict(sapiensid=dict(collection=dict(foreground_probe='audit'),
                                              execution=dict(reference_bytes=2**21))))
    row=dict(id='id',embedding=v.tobytes())
    with audit.scope(config):
        audit.remember('id', v, -v)
        bad=dict(row,embedding=b'other')
        audit.supply(bad)
        assert '_owner_probe' not in bad
        audit.supply(row)
        d={'id':{}}
        audit.review([row], d, None)
        assert d['id']['owner_probe']['status']=='no_references'
    audit.supply(row)
    assert '_owner_probe' not in row

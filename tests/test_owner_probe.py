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


def test_face_only_scene_builds_diagnostic_bank_after_decisions(tmp_path):
    from tests.test_recognition_body_identity import configuration
    from tests.test_contact_body_claims import body
    cfg = configuration(tmp_path)
    rows = [body(str(i), i, 55, embedding_foreground='full') for i in range(3)]
    for row in rows:
        row['_vector'] = np.array([1., 0.], dtype='<f4')
    rows[0]['_owner_probe'] = np.array([0., 1.], dtype='<f4').tobytes()
    decisions = {r['id']:dict(role='anchor', person='A') for r in rows}
    audit.review(rows, decisions, None, seeds={'A':rows}, config=cfg)
    assert decisions['0']['owner_probe']['status'] == 'same'
    assert all(v['role']=='anchor' and v['person']=='A' for v in decisions.values())
    assert '_owner_probe' not in rows[0]


def test_coverage_counts_exclusions_and_not_linked_faces(tmp_path):
    from zipfile import ZipFile
    from benchmarks.owner_audit import summarize
    path = tmp_path/'sample.zip'
    goals = [dict(physical_sample=ids) for ids in (['a','b'],['c'],['q'],['b','c'])]
    rows = [dict(id='a',kind='face'), dict(id='b',kind='body',
            decision=dict(owner_probe=dict(status='changed', full=dict(rival=None, margin=None)))),
            dict(id='c',kind='body')]
    with ZipFile(path,'w') as archive:
        archive.writestr('goals.json', json.dumps(dict(observation_exclusions=goals)))
        archive.writestr('observations.jsonl', '\n'.join(map(json.dumps,rows)))
    result = summarize(path)
    assert result['outcomes'] == dict(changed=1, not_compared=1, no_retained_body=1, ambiguous_sample=1)
    assert result['details'][0]['full'] == dict(has_rival=False, margin=None)


def test_anchor_removal_keeps_second_mode_and_all_rivals():
    def row(oid, x, cue):
        return dict(id=oid, cue=cue, _vector=np.array([x, 0.], dtype='<f4'), embedding_foreground='full')
    query = row('q', 1., 0)
    bank = SimpleNamespace(settings={}, modes={'original': [[row('private', 1., 1)], [row('other', .7, 2)]],
                                               'rival': [[row('peer', .8, 3)]]})
    def run():
        return audit.challenge(query, query['_vector'].tobytes(), bank)
    proof = run()
    for side in ('full', 'masked'):
        assert proof[side]['owner'] == 'original'
        assert proof[side]['without_anchor']['owner'] == 'rival'
        assert proof[side]['without_anchor']['changed']
    assert 'private' not in json.dumps(audit.export(proof))
    bank.modes['original'][1] = [row('other', .9, 2)]
    assert not run()['masked']['without_anchor']['changed']
    bank.modes = {'original': [[row('private', 1., 1)]]}
    assert run()['full']['without_anchor']['owner'] is None

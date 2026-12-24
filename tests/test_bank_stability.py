import json
from types import SimpleNamespace
import pytest

from stash_ai.recognition.vtt_bank_guard import review
from tests.test_paired_body_banks import row
from tests.test_vtt_bank_guard import bank_claim


@pytest.mark.parametrize('case,expected', [
    ('confirmed','confirmed'),('missing','missing_path'),('cut','cut_or_unknown'),
    ('duplicate','duplicate'),('rival','different_owner'),('double','ambiguous_path')])
def test_one_reference_changes_close_result(case, expected):
    x,y = [1,0],[0,1]
    bank = SimpleNamespace(settings={}, modes={
        'a': [[row(4,[.12,0],x),row(5,[.07,0],x)]],
        'b': [[row(6,[.092,.03],y),row(7,[.092,.03],y)]]})
    chain = [row(i,x,y) for i in range(3)]
    d = {'1':bank_claim(.095)}
    for r in chain:
        r.update(face_anchor=r['cue']!=1, quality=json.dumps(dict(quality=dict(view_shot=0,
                 pixel_digest='1' if case=='duplicate' else r['id']))))
        if r['face_anchor']:
            d[r['id']] = dict(reason='measured_face_association', role='anchor',
                              status='accepted', person='b' if case=='rival' else 'a')
    graph = [] if case=='missing' else [(chain,None)] * (2 if case=='double' else 1)
    review(chain, d, bank, graph=graph, starts=[2] if case=='cut' else [])
    result = d['1']
    assert result['bank_stability'] == dict(side='full', neighbors=expected, durable=True)
    assert result['person'] == ('a' if case=='confirmed' else None)
    if case!='confirmed':
        assert result['reason']=='unstable_bank_winner'
        assert result['previous_attempts'][0]['person']=='a'
    # An audit-only replay cannot change the accepted person.
    del chain[1]['_paired_input']
    d['1'] = dict(bank_claim(.095), owner_probe=result['owner_probe'])
    review(chain, d, bank)
    assert d['1']['person']=='a' and not d['1']['bank_stability']['durable']


def test_agreement_does_not_override_contact_veto():
    d = bank_claim(.06)
    d['owner_probe'] = dict(status='same')
    review([dict(id='q',quality=json.dumps(dict(quality=dict(box_overlap=.6))))], {'q':d}, None)
    assert d['reason']=='weak_contact_bank'

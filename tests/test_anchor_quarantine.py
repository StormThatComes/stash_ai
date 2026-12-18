import json
from types import SimpleNamespace
import numpy as np

from stash_ai.recognition.anchor_influence import quarantine, REASON


def example():
    def row(i, direction, person=None):
        v = np.array(direction, dtype='<f4')
        return dict(id=str(i), scan='s', cue=i, _vector=v, _paired_input=v.tobytes(),
                    face_person=person, embedding_foreground='full',
                    quality=json.dumps({'quality':{'pixel_digest':str(i)}}))
    rows = [row(0,[1,0],'a'),row(1,[.8,.6],'b'),row(2,[.8,.6],'b'),
            row(3,[1,0]),row(4,[1,0])]
    bank = SimpleNamespace(settings=dict(match_threshold=.65, cohesion_threshold=.5, ambiguity_margin=.01,
                                          attach_min_support=2,min_appearance_distance=0),
                           seeds={'a':rows[:1],'b':rows[1:3]},modes={'a':[rows[:1]],'b':[rows[1:3]]})
    decisions = {r['id']:dict(role='anchor' if r['face_person'] else 'auxiliary',
                             person=r['face_person'], reason='measured_face_association',status='accepted')
                 for r in rows}
    return rows, decisions, bank


def test_replay_once_with_confirmed_competitor_and_independent_reversals():
    rows, d, bank = example()
    held = quarantine(rows, d, bank, {})
    assert held == {'0':dict(reason=REASON, reversals=2, rival='b', original='a')}
    assert not quarantine(rows, d, bank, held)
    assert d['0']['person']=='a'
    rows[-1]['quality'] = rows[-2]['quality']
    assert not quarantine(rows, d, bank, {})


def test_missing_alternate_or_unconfirmed_rival_never_disables_a_seed():
    rows, d, bank = example()
    rows[0]['_owner_probe'] = rows[0].pop('_paired_input')
    assert not quarantine(rows,d,bank,{})
    rows, d, bank = example()
    bank.seeds['b'].pop()
    assert not quarantine(rows,d,bank,{})
    rows, d, bank = example()
    rows[3]['_paired_input'] = rows[1]['_paired_input']
    assert not quarantine(rows,d,bank,{})

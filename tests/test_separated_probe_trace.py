import json
from types import SimpleNamespace
import pytest

from stash_ai.recognition.separated_probe import verify, stages
from tests.test_paired_body_banks import row


@pytest.mark.parametrize('case,skip', [
    ('missing','no_path'), ('endpoint','missing_neighbor'), ('vector','masked_vector_unavailable'),
    ('empty','no_banks'), ('incomplete','incomplete_banks'), ('conflict','different_owner'),
    ('low','score_rejected'), ('rival','owner_conflict'), ('cut','cut'),
    ('duplicate','duplicate_claim'), ('ok',None)])
def test_requested_to_confirmed(case, skip):
    x = [1,0]
    rows = [dict(row(i,x,x), face_anchor=i!=1) for i in range(3)]
    for i,r in enumerate(rows):
        r.update(seconds=i, quality=json.dumps(dict(quality=dict(view_shot=0,pixel_digest=str(i),
            foreground_probe=dict(status='consistent'),single_box_review=dict(alternate_requested=i==1)))))
    frozen = SimpleNamespace(modes={'a':[[rows[0],rows[2]]]})
    settings = dict(attach_min_support=2,min_appearance_distance=0,
                    cohesion_threshold=.5,match_threshold=.5,ambiguity_margin=.1)
    decisions = {str(i):dict(person='a',status='accepted',reason='measured_face_association',
                             role='anchor') for i in (0,2)}
    d = decisions['1'] = dict(person=None,status='withheld',
        reason='ambiguous_or_insufficient_face_body_bank', query_owner='a')
    graph = [(rows, None)]
    if case=='missing':
        graph = None
    if case=='endpoint':
        graph = [(rows[:2], None)]
    if case=='duplicate':
        graph *= 2
    if case=='vector':
        del rows[1]['_paired_input']
    if case=='empty':
        frozen = None
    if case=='incomplete':
        del rows[2]['_paired_input']
    if case=='conflict':
        decisions['2']['person'] = 'b'
    if case=='low':
        settings['match_threshold'] = 1.1
    if case=='rival':
        d['rival'] = 'b'
    verify(rows, decisions, frozen, settings, graph, [1] if case=='cut' else [])
    result = d['separated_probe']
    assert result.get('skip') == skip
    steps = set(stages(dict(decision=d)))
    assert 'requested' in steps
    assert ('vector' in steps) == (case!='vector')
    if skip:
        assert 'skip.' + skip in steps and d['person'] is None
    else:
        assert {'both_witnesses','confirmed','supported','complete'} <= steps
        assert d['role']=='auxiliary' and d['reference_scope']=='none'


def test_unmeasured_request_is_never_counted_as_a_vector():
    assert list(stages(dict(rejection='person_kim_missing'))) == ['requested','skip.collection_rejected']
    assert list(stages({})) == ['requested','skip.not_recorded']

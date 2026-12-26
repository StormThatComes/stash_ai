import pytest

from stash_ai.recognition.assignment_explanation import body, FOREGROUND_PROOFS


@pytest.mark.parametrize('reason', FOREGROUND_PROOFS)
def test_foreground_explanation_uses_terminal_evidence_only(reason):
    proof = dict(reason=reason, reference_scope='scene', previous_attempts=[dict(reason='prior')],
                 inactive=dict(minimum=.01, witness_ids=['unrelated']))
    key = FOREGROUND_PROOFS[reason]
    if key:
        proof[key] = dict(minimum=.6, scores=[.5, .7], witness_ids=['one', 'two'], adjacent='near')
    elif reason == 'mask_unexplained_head':
        proof['unexplained_face_fraction'] = .85
    item, = body(proof, linked_face=None, role='auxiliary', status='accepted', policy='id',
                 current=True, merges={}, target='person')['decisions']
    assert item['summary'] and 'See the retained' not in item['summary']
    assert item['reference_role'] == 'scene-local auxiliary'
    assert item['previous_attempts'] == [{'reason': 'prior'}]
    if key:
        assert item['metrics']['mask_minimum'] == .6
        assert item['metrics']['mask_scores_2'] == .7
        assert [r['observation'] for r in item['references']] == ['one', 'two', 'near']
    elif reason == 'mask_unexplained_head':
        assert item['metrics']['unexplained_face_fraction'] == .85

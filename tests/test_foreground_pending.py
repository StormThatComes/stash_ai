import pytest

from stash_ai.recognition.contact_face_evidence import VERSION
from tests.test_foreground_identity import sample, trial, change, lone


@pytest.mark.parametrize('bad', [None, 'protected', 'wrong_face', 'supported', 'no_border'])
def test_upper_body_gap_cannot_start_a_new_close_up_identity(bad):
    r, d = lone(0)
    r['face'] = 'f'
    change(r, border_edges=int(bad != 'no_border'),
           contact_face_evidence=dict(version=VERSION, face='other' if bad == 'wrong_face' else 'f',
                                      confirmed=False, reason='mask_upper_body_gap'),
           contact_review=dict(stages=dict(validated=True, final_mask=True), signals=['incomplete_close_view']))
    items = [(r, d)]
    if bad == 'supported':
        items.append(lone(1))
    trial(items, record={'protected_turn_owners': ['loose'] if bad == 'protected' else []})
    assert (d['reason'] == 'unresolved_mask_singleton') == (bad is None)
    if not bad:
        assert d['person'] is None and d['previous_attempts'][-1]['person'] == 'loose'


@pytest.mark.parametrize('condition', ['gap', 'rejected', 'known_face', 'no_partner', 'no_overlap', 'no_blocker'])
def test_partner_veto_requires_independent_context(condition):
    r, d = lone(1)
    d.update(track_blocker=dict(reason='no_root' if condition == 'no_blocker' else 'unresolved_partner'))
    change(r, source_gap=condition != 'rejected', box_overlap=0 if condition == 'no_overlap' else .5)
    r.update(face_rejected='poor' if condition == 'rejected' else None, face_anchor=condition == 'known_face')
    context = [sample(i, name=f'p{i}') for i in range(2)]
    for _, decision in context:
        decision.update(status='accepted', reason='body_scene_core')
    trial([(r, d), *context[:1 if condition == 'no_partner' else 2]])
    assert (d['reason'] == 'unresolved_mask_singleton') == (condition in ('gap', 'rejected'))
    if d['status'] == 'withheld':
        assert d['previous_attempts'][-1]['track_blocker']['reason'] == 'unresolved_partner'

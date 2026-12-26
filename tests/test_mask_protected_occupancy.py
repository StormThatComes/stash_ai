"""Existing evidence elsewhere cannot clear a measured mixed silhouette."""
import pytest

from tests.test_foreground_identity import sample, trial


@pytest.mark.parametrize('bad', [None, 'one', 'same_cue', 'elsewhere', 'not_a_voter',
                                 'different_person', 'provisional', 'anchor', 'no_pixels'])
def test_retained_context_does_not_restore_an_unexplained_head(bad):
    group = [sample(0), sample(0 if bad == 'same_cue' else 1, name='second'), sample(3)]
    for row, d in group[:2]:
        d.update(status='accepted', reason='body_scene_core', role='anchor')
    first, other, (row, decision) = group
    decision.update(status='accepted', reason='body_core_attachment',
                    witness_ids=[first[0]['id'], other[0]['id']])
    if bad == 'one':
        other[1]['role'] = 'auxiliary'
    if bad == 'elsewhere':
        other[0]['scan'] = 'external'
    if bad == 'not_a_voter':
        decision['witness_ids'].pop()
    if bad == 'different_person':
        other[1]['person'] = 'other'
    if bad == 'provisional':
        other[1]['status'] = 'provisional'
    if bad == 'anchor':
        decision['role'] = 'anchor'
    occupied = {} if bad == 'no_pixels' else {row['id']: .86}
    trial(group, record=dict(protected_turn_owners=['p'], unsupported_heads=occupied))
    if bad:
        assert decision['person'] == 'p' and decision['status'] == 'accepted'
    else:
        assert decision['person'] is None and decision['status'] == 'withheld'
        assert decision['reason'] == 'mask_unexplained_head'
        assert decision['previous_attempts'][-1]['reason'] == 'body_core_attachment'
        assert decision['unexplained_face_fraction'] == .86
        assert all(d['person'] == 'p' and d['role'] == 'anchor' for _, d in group[:2])

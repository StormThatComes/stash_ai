from copy import deepcopy

from stash_ai.recognition.contact_attachment import assessment, attach, eligible
from tests.test_contact_attachment import evidence


def candidate(axis='head_shoulder_mismatch'):
    check = evidence((76, 96))
    upper = check['same_frame']['upper_body']
    upper['peers'][0].update(head_error=.70, face_fraction=.02)
    upper['checks']['shoulders'] = axis
    upper.update(head_error=.08)
    return check


def temporal():
    return dict(reason='missing_opposite_endpoint', neighbours=[
        dict(reason='confirmed', credible_rival=False, own_observation='b',
             own_score=.7, threshold=.6, gap_seconds=1.)])


def test_axis_does_not_override_strong_ownership_or_make_an_anchor():
    check = candidate()
    assert assessment(check)['reason'] == 'head_over_shoulder_axis'
    d = {1:dict(person=None, status='withheld', reason='unconfirmed_contact_face')}
    attach([dict(id=1, scan=1, cue=1, face_person='a')], d, {1:check}, {'a':'p'})
    assert (d[1]['person'], d[1]['role'], d[1]['reference_scope']) == ('p','auxiliary','none')
    assert not check['same_frame']['confirmed']
    for changes in (dict(landmark_contact=True), dict(head_error=None), dict(head_error=.25),
                    dict(pose_fraction=.02), dict(face_fraction=.031)):
        bad = deepcopy(check)
        bad['same_frame']['upper_body']['peers'][0].update(changes)
        assert not eligible(bad)
    assert not eligible(dict(check, competing_body='b'))
    check['same_frame']['upper_body']['mask']['corridor_support'] = .89
    assert not eligible(check)


def test_torso_axis_needs_a_clean_independent_neighbour():
    check = candidate('head_torso_mismatch')
    check['same_frame']['full_body_reason'] = 'head_torso_mismatch'
    assert not eligible(check)
    check['temporal'] = temporal()
    assert assessment(check)['reason'] == 'corroborated_torso_axis'
    for changes in (dict(own_score=.59), dict(credible_rival=True), dict(gap_seconds=2.1),
                    dict(own_observation=None)):
        bad = deepcopy(check)
        bad['temporal']['neighbours'][0].update(changes)
        assert not eligible(bad)
    check['temporal']['reason'] = 'temporal_identity_conflict'
    assert not eligible(check)


def test_only_short_gaps_with_all_peers_clear_can_use_one_side():
    check = candidate('confirmed')
    upper = check['same_frame']['upper_body']
    upper['checks']['mask'] = 'mask_upper_body_gap'
    upper['mask'].update(confirmed=False, max_gap=.11)
    check['temporal'] = temporal()
    assert not eligible(check)
    upper['peers'] = [dict(reason='separated_peer_box')]
    check['same_frame']['reason'] = 'mask_upper_body_gap'
    assert assessment(check)['reason'] == 'corroborated_short_gap'
    upper['mask']['max_gap'] = .121
    assert not eligible(check)

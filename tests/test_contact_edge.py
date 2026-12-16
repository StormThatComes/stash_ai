from copy import deepcopy
from types import SimpleNamespace

import numpy as np

from stash_ai.recognition.contact_attachment import assessment, eligible
from stash_ai.recognition.contact_mask_path import ContactRegion
from tests.test_contact_attachment import evidence


def test_edge_evidence_is_measured_in_global_coordinates():
    region = ContactRegion((20, 10, 40, 50), [])
    mask = np.zeros((20, 20), bool)
    bounds = (45, 28, 65, 48)
    mask[:, 9:15] = True
    assert region.mask_hits(bounds, mask) == (120, 0)
    assert region.face_edge_only(bounds, mask)
    mask[0, 8] = True
    assert not region.face_edge_only(bounds, mask)
    assert not ContactRegion((0, 0, 2, 2), []).face_edge_only((0, 0, 2, 2), mask)
    assert evidence((76, 96))['same_frame']['upper_body']['peers'][0]['face_edge_only']


def test_wider_allowance_only_for_measured_noncompeting_edges():
    check = evidence((76, 96))
    peer = check['same_frame']['upper_body']['peers'][0]
    peer.update(head_error=.70, face_fraction=.10, pose_fraction=.01)
    assert assessment(check)['reason'] == 'peripheral_face_contact' and eligible(check)
    for changes in (dict(head_error=None), dict(head_error=.25), dict(head_error=float('inf')),
                    dict(landmark_contact=True), dict(face_edge_only=False), dict(face_fraction=.101),
                    dict(pose_fraction=.011), dict(competing_head=True)):
        other = deepcopy(check)
        other['same_frame']['upper_body']['peers'][0].update(changes)
        assert not eligible(other)
    del peer['face_edge_only']
    assert not eligible(check)
    peer['face_edge_only'] = True
    check['same_frame']['peers'].append(dict(reason='peer_mask_unavailable'))
    assert not eligible(check)


def test_previous_collection_can_still_veto_but_is_not_current():
    from stash_ai.recognition.config import defaults
    from stash_ai.recognition.body_observations import contract, compatible_contracts
    from stash_ai.recognition.person_association import previous_version
    cfg = SimpleNamespace(data=defaults())
    with previous_version('contact-head-ownership-v19'):
        old = contract(cfg)
    keys = compatible_contracts(cfg)
    assert keys[0] == contract(cfg) != old and old in keys[1:]

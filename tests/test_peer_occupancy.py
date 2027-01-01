import json
import sqlite3
from types import SimpleNamespace
import zlib

import numpy as np
import pytest

from stash_ai.recognition.auxiliary_ownership import review
from stash_ai.recognition.body_retry import retryable
from stash_ai.recognition.peer_occupancy import reservations
from tests.test_auxiliary_ownership import claim, sample


def pose(head=(), *, enabled=True):
    points = list(head) + [[-1, -1]] * (5-len(head))
    bounds = [10, 5, 50, 25]
    return json.dumps(dict(bounds=bounds, keypoints=points, mask_usage=dict(contact_confirmation=enabled),
                           pose_refinement=dict(bounds=bounds, mask_valid=True, mask_pixels=400)))


@pytest.mark.parametrize('case', ['peer', 'owner', 'missing', 'disabled', 'budget', 'ambiguous', 'anchor'])
def test_mask_reservation_only_vetoes_the_matching_anonymous_attachment(case):
    db = sqlite3.connect(':memory:')
    db.row_factory = sqlite3.Row
    db.executescript('''
        CREATE TABLE body_observations(id, scan, cue, contract, rejected, geometry);
        CREATE TABLE body_quality_masks(observation, mask);
    ''')
    db.execute("INSERT INTO body_observations VALUES ('p','s',0,'v','person_face_association_ambiguous',?)",
               (pose(enabled=case!='disabled'),))
    mask = np.indices((20,40))[1] < 20
    for key, pixels in [('q',~mask),('p',mask)]:
        db.execute('INSERT INTO body_quality_masks VALUES (?,?)',
                   (key, b'broken' if case=='missing' and key=='p' else zlib.compress(np.packbits(pixels))))
    row = dict(sample(detected_people=2, contact_review=dict(review_before_promotion=True)), geometry=pose())
    faces = [(0,'a',SimpleNamespace(box=(10,5,20,20)))] * (2 if case=='ambiguous' else 1)
    occupied = reservations(db,'s','v',[row],faces,10 if case=='budget' else 5000)
    d = claim(person='b' if case=='owner' else 'a', role='anchor' if case=='anchor' else 'auxiliary',
              score=.5, minimum=.2)
    review([row], {'q':d}, dict(peer_masks=occupied), None)
    if case=='peer':
        assert d['reason']=='face_in_peer_mask' and d['person'] is None
        assert d['peer_mask_coverage']['peer_fraction']==1.
        assert not retryable(row,d,{})
    else:
        assert d['status']=='accepted'
    db.close()


@pytest.mark.parametrize('case', ['contested', 'another', 'minimum', 'visible', 'no_review', 'other_cue'])
def test_unresolved_joint_claim_needs_a_disputed_head_and_opposing_scores(case):
    row = dict(sample(contact_review=dict(review_before_promotion=case!='no_review')),
               geometry=pose([[15,10]] if case=='visible' else []))
    peer = dict(sample('p',cue=int(case=='other_cue')),face='f',face_rejected='face_too_small',
                geometry=pose([[15,10],[22,10]]))
    d = claim(reason='joint_body_claim',score=.5,minimum=.2)
    prior = claim(person='b' if case=='another' else 'a', threshold=.1,score=.41,
                  minimum=.1 if case=='minimum' else .25)
    other = dict(reason='body_copresence_conflict',status='withheld',person=None,previous_attempts=[prior])
    review([row,peer],dict(q=d,p=other),{},None)
    assert (d['reason']=='contested_joint_body') == (case=='contested')
    assert other['person'] is None
    if case=='contested':
        assert d['previous_attempts'][-1]['score']==.5
        assert not retryable(row,d,{})

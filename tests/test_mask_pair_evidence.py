"""A missing peer mask never stands for measured disjoint foregrounds."""
import json

import pytest

from stash_ai.recognition.contact_face_evidence import VERSION
from tests.test_foreground_identity import sample, change, trial


def pair(faces=False):
    items = [sample(0, score=.51), sample(1, score=.51)]
    for i, (row, d) in enumerate(items):
        pose = json.loads(row['geometry'])
        pose['pose_refinement'].update(mask_score=.91, separated=i == 0,
                                       support_indices=[0,1,2,3,5,6,11,12])
        row['geometry'] = json.dumps(pose)
        change(row, mask_overlap_peak=None if i else 0., box_overlap=0. if i else .45,
               unverified_box_peak=None, overlap=0., source_gap=False)
        if faces:
            row.update(face='f'+str(i), _face_vector=.45)
            change(row, contact_face_evidence=dict(face=row['face'], version=VERSION,
                                                    confirmed=True, reason='same_frame_head_torso'))
    return items


@pytest.mark.parametrize('bad', [None,'dual','missing','unknown','intersect','gap','weak_face','wrong_face',
                                 'one_face','reserved','rival','repeated','wrong_frame','support','head','far'])
def test_pair_requires_independent_core_and_recorded_isolation(bad):
    items = pair(bad in ('dual','weak_face','wrong_face','one_face'))
    left, right = (r for r, _ in items)
    record = {}
    if bad == 'missing':
        change(right, box_overlap=.45, unverified_box_peak=.45, overlap=.45)
    if bad == 'unknown':
        change(right, box_overlap=None)
    if bad == 'intersect':
        change(left, mask_overlap_peak=.01)
    if bad == 'gap':
        change(left, source_gap=True)
    if bad in ('dual','far'):
        right['seconds'] = 35
    if bad == 'dual':
        change(right, box_overlap=.02, unverified_box_peak=.02, overlap=.02)
    if bad == 'weak_face':
        left['_face_vector'] = .1
    if bad == 'wrong_face':
        left['face'] = 'another'
    if bad == 'one_face':
        left.pop('_face_vector')
    if bad == 'reserved':
        record['masked_face_claims'] = [(1,'p','f')]
    if bad == 'rival':
        items.append(sample(1, name='rival', person='q', score=.50))
    if bad == 'repeated':
        change(right, pixel_digest='r0')
    if bad == 'wrong_frame':
        change(right, frame_size=[500,600])
    if bad == 'head':
        change(left, contact_review=dict(signals=['extra_head']))
    result = trial(items, record=record, contact_birth_support=3 if bad == 'support' else 2)
    for oid in ('r0','r1'):
        d = result[oid]
        if bad in (None,'dual'):
            assert (d['status'],d['role'],d['reason']) == ('accepted','auxiliary','mask_pair_evidence')
            assert d['reference_scope'] == 'scene' and d['mask_pair']['witness_ids'] == ['r0','r1']
            assert d['mask_pair']['dual'] == (bad == 'dual')
        else:
            assert d['status'] != 'accepted'

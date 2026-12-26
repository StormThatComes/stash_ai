"""Both sides of a cut must supply direct independent evidence."""
import json

import pytest

from stash_ai.recognition.contact_face_evidence import VERSION
from stash_ai.recognition.foreground_identity import Scene
from tests.test_foreground_identity import change, sample, separated


@pytest.mark.parametrize('bad', [None,'ends','frozen','contested','rival','weak','duplicate',
                                  'bad_link','assigned','unsupported','occupied','clock'])
def test_joint_assignment_survives_fragmenting_the_support_group(bad):
    from types import SimpleNamespace
    from stash_ai.recognition.body_identity import defaults
    from stash_ai.recognition.foreground_assignment import across
    items = [sample(0), sample(1,person='q'), sample(2,person=None), sample(3,person=None),
             sample(2,person='u',name='u'), sample(3,person='v',name='v')]
    for r, d in items:
        separated(r, r['cue'])
        change(r, mask_overlap_peak=0.)
        g = json.loads(r['geometry'])
        g['pose_refinement'].update(mask_score=.95, support_indices=[0,1,2,5,6,11])
        r['geometry'] = json.dumps(g)
        if not d['person']:
            d.update(status='withheld', reason='body_anchor_keypoint_rules')
        r.update(scan='a' if r['cue'] == 0 else 'b', selected=True)
        if bad == 'ends' and r['cue'] == 3:
            r.update(scan='c')
        r.update(person=d.get('person'), status=d['status'], proof=d)
    left = items[4][0]
    left.update(face='f', _face_vector=.6)
    change(left, contact_face_evidence=dict(face='f',version=VERSION,confirmed=bad != 'bad_link'))
    if bad == 'frozen':
        items[0][0]['selected'] = False
    if bad == 'assigned':
        items[1][0]['face_person'] = 'another'
    if bad == 'contested':
        items[0][1].update(contested_by='u')
    if bad == 'duplicate':
        change(items[3][0], pixel_digest='r0')
    if bad == 'clock':
        items[5][0]['seconds'] = 1.
    def compare(row, witnesses):
        other, = witnesses
        ids = {row['id'], other['id']}
        if ids == {'u','v'}:
            value = .355
        elif ids == {'r0','r1'}:
            value = .38 if bad == 'weak' else .58
        elif bad == 'rival' and ids == {'u','r3'}:
            value = .34
        else:
            value = .48 if all(i.startswith('r') for i in ids) else .14
        return value, value
    cfg = dict(defaults(), min_support=3 if bad == 'unsupported' else 2, contact_birth_support=2,
               min_appearance_distance=0, track_similarity_threshold=.34, match_threshold=.36,
               cohesion_threshold=.315, ambiguity_margin=.01, scene_match_bonus=.09)
    record = dict(masked_face_claims=[(2,'p','f')]) if bad == 'occupied' else {}
    scene = Scene([r for r,d in items], {r['id']:d for r,d in items}, cfg,
                  SimpleNamespace(compare_query=compare), SimpleNamespace(allows=lambda *args:True),record)
    results = list(across(scene))
    if bad in (None, 'ends'):
        (_, groups, proof), = results
        assert [len(g) for _, g in groups] == [2,4]
        assert len(proof['witness_ids']) == 6
        assert len({k for k,_ in groups}) == 2
    else:
        assert results == []
    assert all(d['status'] != 'accepted' for _,d in items)

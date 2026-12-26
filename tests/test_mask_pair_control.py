"""A partial head may corroborate a return, without getting a body assignment."""
import json
from types import SimpleNamespace

import pytest

from stash_ai.recognition.body_identity import defaults
from stash_ai.recognition.foreground_identity import Scene
from tests.test_foreground_identity import sample, change
from tests.test_mask_pair_evidence import pair


@pytest.mark.parametrize('bad',[None,'duplicate','competing','weak','clock','face','peer','protected',
                                 'wrong','control','support','long','shared','occupied','frozen'])
def test_third_view_and_distinct_competitor_are_controls_only(bad):
    from stash_ai.recognition.foreground_pair_control import supported
    a,b = pair()
    witness,decision = sample(0,person=None,name='control')
    change(witness,mask_overlap_peak=0.,overlap=0.)
    g = json.loads(witness['geometry'])
    g['pose_refinement'].update(mask_score=.95,support_indices=[0,1,2,3,6])
    witness['geometry'] = json.dumps(g)
    decision.update(status='withheld',reason='body_anchor_keypoint_rules')
    items = [(witness,decision),a,b,sample(0,person='peer',name='x'),sample(2,person='peer',name='y')]
    for i,(r,d) in enumerate(items):
        if i in (1,2):
            r.update(cue=i,seconds=float(i))
        if i == 2:
            d.update(person='q',reason='body_scene_core')
        if i in (3,4):
            d.update(status='accepted',reason='body_scene_core')
        r.update(scan='old' if r['cue']<2 else 'new', person=d['person'],status=d['status'],
                 proof=d,selected=True,clock_origin=0 if r['cue']<2 or bad=='clock' else 2)
    if bad == 'duplicate':
        change(witness,pixel_digest='r0')
    if bad == 'face':
        witness['_face_vector'] = .8
    if bad == 'protected':
        decision.update(contested_by='other')
    if bad == 'wrong':
        change(witness,frame_size=[1200,900])
    if bad == 'control':
        change(witness,mask_overlap_peak=None)
    if bad == 'long':
        b[0]['seconds'] = 10.
    if bad == 'shared':
        change(witness,contact_review={'signals':['extra_head']})
    if bad == 'frozen':
        a[0]['selected'] = False
    if bad == 'peer':
        items.pop()
    def compare(r,bank):
        ids = {r['id'],bank[0]['id']}
        if ids <= {'control','r0','r1'}:
            value = .32 if bad=='weak' and 'control' in ids else .55
        elif ids == {'x','y'}:
            value = .40
        else:
            value = .52 if bad=='competing' else .12
        return value,value
    cfg = dict(defaults(),match_threshold=.36,cohesion_threshold=.315,ambiguity_margin=.01,
               min_support=3 if bad=='support' else 2,contact_birth_support=2,
               scene_match_bonus=.09,min_appearance_distance=0)
    record = dict(masked_face_claims=[(2,'p','f')]) if bad=='occupied' else {}
    scene = Scene([r for r,d in items],{r['id']:d for r,d in items},cfg,
                  SimpleNamespace(compare_query=compare),SimpleNamespace(),record)
    results = list(supported(scene))
    if bad:
        assert results == []
    else:
        (owner, rows, proof), = results
        assert owner == 'p' and len(rows) == 2
        assert len(proof['witness_ids']) == 5
    assert decision['person'] is None

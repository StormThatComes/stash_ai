"""Neither a lone back view nor a failed anchor rule can create an identity."""
import json
import pytest
from tests.test_foreground_identity import sample, trial, change


def pair():
    items = []
    for cue in [0,1]:
        r,d = sample(cue, score=.49, person=None if cue else 'owner')
        g = json.loads(r['geometry'])
        g['pose_refinement'].update(separated=True, mask_score=.95,
            support_indices=[4,5,6,12] if cue else [3,4,5,6,11,12])
        r['geometry'] = json.dumps(g)
        r['seconds'] = 35.1+2.35*cue
        review = json.loads(r['quality'])['quality']['contact_review']
        review['risk'] = 'no_signal'
        change(r, source_gap=False, mask_overlap_peak=0., contact_review=review)
        d.update(anchor_pixel_gate=dict(eligible=True))
        if cue:
            d.update(status='withheld',reason='body_anchor_keypoint_rules',
                     attachment_blocker='no_eligible_core')
        else:
            d.update(reason='body_scene_core',role='anchor')
        other = sample(cue, name=f'p{cue}', person=None, score=.17)
        other[1].update(status='withheld', reason='body_anchor_quality')
        items.extend([(r,d),other])
    return items


def test_rear_witness_is_scene_only_and_preserves_why_it_was_withheld():
    result = trial(pair())
    for k in ('r0','r1'):
        assert result[k]['status'] == 'accepted'
        assert result[k]['person'] == 'owner'
        assert result[k]['reference_scope'] == 'scene' and result[k]['role'] == 'auxiliary'
        assert result[k]['mask_pair']['rear_witness']
    assert result['r1']['previous_attempts'][-1]['reason'] == 'body_anchor_keypoint_rules'
    assert result['p0']['status'] == result['p1']['status'] == 'withheld'


@pytest.mark.parametrize('bad', ['rival','repeat','weak','gap','other_scan','different_face',
                                 'reuse','unseen','mixed','head','front','third','support','limit',
                                 'unlinked','ambiguous','insufficient_pixels','disputed'])
def test_rear_witness_cannot_override_conflicting_evidence(bad):
    items = pair()
    r,d = items[2]
    if bad == 'rival': items[1][0]['score'] = .47
    if bad == 'repeat': change(r,pixel_digest='r0')
    if bad == 'weak': r['score'] = .43
    if bad == 'gap': r['seconds'] += 30
    if bad == 'other_scan': r['scan'] = 'other'
    if bad == 'different_face': r['face'] = 'f'
    if bad == 'reuse': d['query_only_reason'] = 'contact_pose_recovered'
    if bad == 'unseen': items.pop()
    if bad == 'mixed': change(r,mask_overlap_peak=.01)
    if bad in ('head','front'):
        g = json.loads(r['geometry'])
        g['pose_refinement']['support_indices'] = [5,6,12]+([0] if bad=='front' else [])
        r['geometry']=json.dumps(g)
    if bad == 'third': items.append(sample(1,name='third',person='q',score=.53))
    if bad == 'unlinked': d.pop('attachment_blocker')
    if bad == 'ambiguous': items.append(sample(4,name='elsewhere',person='q',score=.54))
    if bad == 'insufficient_pixels': d['anchor_pixel_gate']['eligible']=False
    if bad == 'disputed': d['contested_by']=['rival']
    options = dict(min_support=3) if bad=='support' else dict(contact_max_cues=1) if bad=='limit' else {}
    result = trial(items, **options)
    assert result['r0']['status'] == 'provisional' and result['r1']['status'] == 'withheld'

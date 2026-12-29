import json

import pytest

from tests.test_foreground_identity import change, sample, trial


@pytest.mark.parametrize('bad', [None, 'one', 'weak', 'camera', 'remote', 'face', 'role', 'overlap',
                                 'attached', 'attached_face', 'unrelated', 'attached_weak'])
def test_twin_persistent_positions_disprove_anonymous_core_without_promoting_peers(bad):
    items = []
    for cue, name, left, owner in [(0, 'a', 10, 'p'), (0, 'x', 450, None),
                                   (1, 'b', 450, 'p'), (1, 'y', 10, None)]:
        row, d = sample(cue, person=owner, name=name, score=.4)
        pos = 50 if bad == 'overlap' and left == 450 else left
        bounds = [pos, 50, pos + 140, 450]
        pose = json.loads(row['geometry'])
        pose['bounds'] = pose['pose_refinement']['bounds'] = bounds
        row.update(geometry=json.dumps(pose), scores={'x': .89} if name == 'b' else
                   {'y': .5 if bad in ('weak','attached_weak') else .84} if name == 'a' else {})
        if bad == 'face' and name == 'a':
            row['face_person'] = 'p'
        if cue and bad == 'remote':
            row['seconds'] = 30.
        change(row, frame_signature=('ff' if cue and bad == 'camera' else '11') * 48, view_shot=0)
        if owner:
            d.update(reason='body_scene_core', role='auxiliary' if bad == 'role' else 'anchor', status='accepted')
        else:
            d.update(reason='body_anchor_keypoint_rules', status='withheld')
        if name != 'x' or bad != 'one':
            items.append((row, d))
    if bad in ('attached', 'attached_face', 'unrelated', 'attached_weak'):
        r,d = sample(3, person='p', name='q')
        d.update(status='accepted', reason='body_core_attachment', role='auxiliary',
                 witness_ids=['a','b' if bad!='unrelated' else 'z'], reference_count=2)
        if bad=='attached_face':
            r['face_person']='confirmed'
        items.append((r,d))
    result = trial(items)
    if bad == 'attached':
        assert result['q']['status']=='withheld' and not result['q']['person']
        assert result['q']['previous_attempts'][-1]['reason']=='body_core_attachment'
        bad = None
    for name in ('a', 'b'):
        assert result[name]['reason'] == ('body_scene_core' if bad else 'conflicting_body_positions')
        assert result[name]['person'] == ('p' if bad else None)
    assert result['y']['status'] == 'withheld'


@pytest.mark.parametrize('bad', [None, 'near', 'different_shot', 'large', 'weak', 'gap', 'not_crowded'])
def test_fleeting_small_core_cannot_beat_a_stronger_visible_rival(bad):
    items = []
    for cue, name, left, owner in [(0, 'a', 10, 'p'), (0, 'x', 200, None), (0, 'z', 320, None),
                                   (1, 'b', 450, 'p'), (1, 'y', 140, None), (1, 'w', 240, None)]:
        row, d = sample(cue, person=owner, name=name, score=.4)
        pos = 160 if bad == 'near' and left == 450 else left
        bounds = [pos, 50, pos + 110, 450]
        pose = json.loads(row['geometry'])
        pose['pose_refinement']['mask_pixels'] = 34000 if bad == 'large' else 15000
        pose['bounds'] = pose['pose_refinement']['bounds'] = bounds
        row.update(geometry=json.dumps(pose), scores={'y': .41 if bad == 'weak' else .58} if name == 'a' else {})
        change(row, frame_signature='20' * 48, source_gap=bad == 'gap',
               view_shot=cue if bad == 'different_shot' else 0)
        if owner:
            d.update(reason='body_scene_core', role='anchor', status='accepted')
        else:
            d.update(reason='body_anchor_keypoint_rules', status='withheld')
        if bad != 'not_crowded' or name not in ('z', 'w'):
            items.append((row, d))
    result = trial(items)
    for name in ('a', 'b'):
        assert result[name]['reason'] == ('body_scene_core' if bad else 'ambiguous_background_motion')
        assert result[name]['person'] == ('p' if bad else None)
    assert result['y']['status'] == 'withheld'

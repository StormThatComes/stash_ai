import json

import pytest

from tests.test_foreground_identity import change, sample, trial


@pytest.mark.parametrize('bad', [None, 'one', 'weak', 'camera', 'remote', 'face', 'role', 'overlap'])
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
                   {'y': .5 if bad == 'weak' else .84} if name == 'a' else {})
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
    result = trial(items)
    for name in ('a', 'b'):
        assert result[name]['reason'] == ('body_scene_core' if bad else 'conflicting_body_positions')
        assert result[name]['person'] == ('p' if bad else None)
    assert result['y']['status'] == 'withheld'

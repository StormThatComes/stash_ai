import json

import pytest

from tests.test_foreground_identity import change, sample, trial


@pytest.mark.parametrize('bad', [None, 'one', 'weak', 'camera', 'remote', 'face', 'role', 'overlap',
                                 'attached', 'attached_face', 'unrelated', 'attached_weak','large_core','stale_core','truncated_core'])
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
    if bad in ('large_core','stale_core','truncated_core'):
        from stash_ai.recognition.config import digest
        core=['a','b']
        for cue in range(2,9):
            r,d = sample(cue,person='p')
            d.update(status='accepted',reason='body_scene_core',role='anchor')
            core.append(r['id'])
            items.append((r,d))
        r,d = sample(10,person='p',name='q')
        d.update(status='accepted',reason='body_core_attachment',role='auxiliary',
                 witness_ids=core[:8],reference_count=len(core))
        if bad!='truncated_core':
            d['witness_set_digest']=digest(sorted(core if bad=='large_core' else core[:-1]+['wrong']))
        items.append((r,d))
    result = trial(items)
    if bad in ('attached','large_core'):
        assert result['q']['status']=='withheld' and not result['q']['person']
        assert result['q']['previous_attempts'][-1]['reason']=='body_core_attachment'
        bad = None
    for name in ('a', 'b'):
        assert result[name]['reason'] == ('body_scene_core' if bad else 'conflicting_body_positions')
        assert result[name]['person'] == ('p' if bad else None)
    assert result['y']['status'] == 'withheld'


@pytest.mark.parametrize('bad', [None, 'near', 'different_shot', 'large', 'weak', 'gap', 'not_crowded','dependent'])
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
    if bad=='dependent':
        r,d = sample(3,person='p',name='q')
        d.update(status='accepted',reason='body_core_attachment',role='auxiliary',
                 witness_ids=['a','b'],reference_count=2)
        items.append((r,d))
    result = trial(items)
    if bad=='dependent':
        assert result['q']['reason']=='ambiguous_background_motion'
        assert result['q']['status']=='withheld' and not result['q']['person']
        bad=None
    for name in ('a', 'b'):
        assert result[name]['reason'] == ('body_scene_core' if bad else 'ambiguous_background_motion')
        assert result[name]['person'] == ('p' if bad else None)
    assert result['y']['status'] == 'withheld'


def test_long_reference_list_retains_the_exact_core(tmp_path):
    from stash_ai.recognition.body_identity import scene_plan
    from stash_ai.recognition.config import digest
    from stash_ai.recognition.database import FaceDatabase
    from tests.test_recognition_body_identity import configuration, scene
    from tests.test_recognition_pose_anchor_rules import metadata
    cfg=configuration(tmp_path)
    cfg.data['sapiensid']['identities'].update(
        contact_max_cues=16, min_support=2, min_appearance_distance=0,
        anchor_keypoint_rules=dict(all=[dict(min=1,points=['nose'])],any=[]))
    with FaceDatabase(cfg.database) as state:
        db=state.connection
        item,ids=scene(db,cfg,vectors=[[1.,.01*i] for i in range(10)])
        for i,oid in enumerate(ids):
            data=metadata(['nose'] if i==9 else [])
            db.execute("UPDATE body_observations SET quality=? WHERE id=?",(json.dumps(data),oid))
        decision=scene_plan(db,item['scan'],cfg)[2][ids[-1]]
        assert decision['reason']=='body_core_attachment'
        assert len(decision['witness_ids'])==8 and decision['reference_count']==9
        assert decision['witness_set_digest']==digest(sorted(ids[:-1]))

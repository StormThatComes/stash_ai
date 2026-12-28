"""Small background subjects keep a local identity without a face vote."""
import json
import sqlite3
import zlib

import numpy as np
import pytest

from tests.test_foreground_identity import sample, trial, change
from tests.helpers.mask_point import invalidate


def views():
    a, d = sample(0)
    b, e = sample(1, person=None)
    d.update(reason='body_scene_core', role='anchor', independent_support=1)
    e.update(reason='body_anchor_keypoint_rules', status='withheld',
             attachment_blocker='no_eligible_core')
    a.update(face='tiny', face_rejected='face_too_small')
    for r in (a, b):
        change(r, source_gap=False, border_edges=0, view_shot=0,
               mask_overlap_peak=0., box_overlap=.45 if r is b else 0.)
        points = [[-1,-1] for _ in range(17)]
        points[4], points[6] = [135,115], [125,153]
        if r is a:
            points[2], points[5] = [150,110], [166,153]
        bounds = [80,80,224,240]
        ref = dict(bounds=bounds, mask_valid=True, mask_pixels=144*160, mask_score=.71,
                   separated=r is b, support_indices=[2,4,5,6] if r is a else [4,5,6,12])
        r['geometry'] = json.dumps(dict(bounds=bounds, keypoints=points, pose_refinement=ref))
    return [(a,d),(b,e)]


@pytest.mark.parametrize('bad',[None,'reverse','duplicate','same','different','rival','protected','core',
                                'no_pixels','accepted','late','weak','another','face','query','limit','reserved'])
def test_local_profile_requires_two_masks_without_a_rival(bad):
    items = views()
    (a,d),(b,e) = items
    rec = dict(profile_pixels={'r0': 4, 'r1': 4})
    opts = {}
    if bad == 'reverse':
        items.reverse()
    if bad == 'duplicate':
        change(b, pixel_digest=a['id'])
    if bad == 'same':
        b['cue'] = 0
    if bad == 'different':
        b['scan'] = 'another'
    if bad == 'rival':
        items.append(sample(1, person='other', name='rival', score=.72))
    if bad == 'protected':
        rec['protected_turn_owners'] = ['p']
    if bad == 'core':
        d.update(status='accepted')
    if bad == 'no_pixels':
        rec['profile_pixels'].pop('r1')
    if bad == 'accepted':
        e.update(status='accepted', person='other')
    if bad == 'late':
        b['seconds'] = 9.
    if bad == 'weak':
        b['score'] = .57
    if bad == 'another':
        items.append(sample(2))
    if bad == 'face':
        b['face_person'] = 'other'
    if bad == 'query':
        change(b, query_only=True)
    if bad == 'limit':
        opts['min_support'] = 3
    if bad == 'reserved':
        rec['masked_face_claims'] = [(1,'p','f')]
    trial(items, record=rec, **opts)
    if bad in (None,'reverse'):
        for decision in (d,e):
            assert decision['person']=='p' and decision['status']=='accepted'
            assert decision['reference_scope']=='scene' and decision['role']=='auxiliary'
            assert decision['mask_pair']['profile_pixels']
        assert a['face_rejected']=='face_too_small'
    else:
        assert not any(v.get('mask_pair',{}).get('profile_pixels') for v in (d,e))


@pytest.mark.parametrize('bad',[None,'borrowed','hidden','withheld','conflicted','hole','overlap','foreign',
                                'island','center','hairline','no-room','peer','link','owner','blur','corrupt','two','score','lost'])
def test_profile_uses_only_visible_mask_pixels_and_a_size_rejection(bad):
    from stash_ai.recognition.foreground_small_profile import collect
    items = views()
    rows = [r for r,_ in items]
    a,b = rows
    invalidate(b,4,bad)
    if bad == 'overlap':
        change(b, mask_overlap_peak=.1)
    if bad == 'foreign':
        g = json.loads(b['geometry'])
        g['pose_refinement']['foreign_prompt_hits'] = 1
        b['geometry'] = json.dumps(g)
    if bad == 'peer':
        q = json.loads(b['quality'])
        q['quality']['contact_review']['peer_only_joints'] = [6]
        b['quality'] = json.dumps(q)
    if bad == 'link':
        a['face'] = 'another'
    if bad == 'owner':
        rows.append(dict(a,id='other',face='free',face_rejected='other'))
    if bad == 'lost':
        change(b,source_gap=True)
    with sqlite3.connect(':memory:') as db:
        db.execute('CREATE TABLE body_observations(scan,cue,face)')
        db.execute('CREATE TABLE body_quality_masks(observation,mask)')
        db.execute('CREATE TABLE observations(scan,cue,id,geometry,rejected)')
        for i,r in enumerate((a,b)):
            pixels = np.ones((160,144),np.uint8)
            box = '[120,98,36,39]'
            if bad in ('hole','island','center','hairline') and i:
                if bad == 'island':
                    pixels[:,56:60] = 0
                    box = '[140,98,36,39]'
                elif bad == 'center':
                    pixels[36:40,58:61] = 0
                elif bad == 'hairline':
                    pixels[39,:] = 0
                else:
                    pixels[47:56,45:56] = 0
                g = json.loads(b['geometry'])
                g['pose_refinement']['mask_pixels'] = int(pixels.sum())
                b['geometry'] = json.dumps(g)
            packed = zlib.compress(np.packbits(pixels).tobytes())
            db.execute('INSERT INTO body_quality_masks VALUES (?,?)',
                       (r['id'],b'bad' if bad=='corrupt' and i else packed))
            reason = 'blurry' if bad=='blur' and i else 'face_too_small'
            if bad=='score' and i:
                reason=None
            db.execute('INSERT INTO observations VALUES (?,?,?,?,?)',
                       ('scene', i, 'free' if i else 'tiny', box, reason))
        if bad=='two':
            db.execute("INSERT INTO observations VALUES ('scene',1,'x','[124,98,28,47]',NULL)")
        found = collect(db,rows,0 if bad=='no-room' else 200000)
    assert (found == {'r0':4,'r1':4}) == (bad is None)


@pytest.mark.parametrize('bad',[None,'reset','unselected','read-only','competing','clock','background','claimed'])
def test_profile_at_a_boundary_requires_ordered_scenes_and_corresponding_views(monkeypatch,bad):
    from types import SimpleNamespace
    from stash_ai.recognition import foreground_small_profile as profiles, foreground_scenes
    from stash_ai.recognition.body_identity import defaults
    from stash_ai.recognition.foreground_identity import Scene
    items = views()
    (a,d),(b,e) = items
    a.update(selected=True,clock_origin=0.)
    b.update(selected=bad!='unselected',clock_origin=1.,scan='new',scene_offset=1)
    if bad == 'reset':
        b['clock_origin']=0.
    if bad == 'clock':
        b['clock_origin']=None
    if bad == 'competing':
        items.append(sample(0,person='q',name='other'))
    if bad == 'claimed':
        b['face_person']='confirmed'
    change(a,frame_signature='11'*48)
    change(b,frame_signature=('ee' if bad=='background' else '11')*48)
    scores = SimpleNamespace(compare_query=lambda *_:(.81,.81))
    cfg=dict(defaults(),min_support=2,scene_match_bonus=.09,contact_birth_support=2,
             match_threshold=.36,cohesion_threshold=.315,ambiguity_margin=.01)
    scene=Scene([r for r,_ in items],{r['id']:v for r,v in items},cfg,scores,
                SimpleNamespace(allows=lambda *_: True),{})
    monkeypatch.setattr(foreground_scenes,'writable',lambda *_: bad!='read-only')
    monkeypatch.setattr(profiles,'collect',lambda *_:{'r0':4,'r1':4})
    result = list(profiles.boundary(None,scene,0,1,100000))
    assert bool(result) == (bad is None)
    if result:
        assert result[0][0]=='mask_pixel_return' and result[0][1]==[('p',[a,b])]

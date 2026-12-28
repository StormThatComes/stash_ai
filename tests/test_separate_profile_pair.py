"""A rejected face box may check geometry but never cast an identity vote."""
import json
import sqlite3
import zlib

import numpy as np
import pytest

from tests.test_foreground_identity import sample, trial, change
from tests.helpers.mask_point import invalidate


def views():
    a, d = sample(0, person=None, score=.65)
    b, e = sample(2, person=None, score=.65)
    e.update(status='withheld', reason='body_anchor_keypoint_rules', attachment_blocker='no_eligible_core')
    d.update(status='withheld', reason='body_anchor_keypoint_rules', attachment_blocker='no_eligible_core')
    for r in (a, b):
        change(r, source_gap=False, mask_overlap_peak=0., unverified_box_peak=.04,
               border_edges=1, view_shot=r['cue'], frame_size=[320,240])
        g = json.loads(r['geometry'])
        g['bounds'] = [0,20,160,220]
        g['pose_refinement'].update(bounds=g['bounds'], mask_score=.89, mask_pixels=32000,
                                    support_indices=[0,1,2,4,6] if r is b else [4,6])
        g['keypoints'] = [[95,90],[105,76],[85,78],[-1,-1],[72,79],[130,135],[55,130]]
        if r is a:
            g['keypoints'][:3] = [[-1,-1]]*3
        r['geometry'] = json.dumps(g)
    return [(a,d),(b,e)]


@pytest.mark.parametrize('bad',[None,'reverse','duplicate','shot','weak','competing','face','second',
                                'independent','owner','claimed','query','match','core','joint','limit',
                                'missing','negative','time','conflict'])
def test_pair_cannot_borrow_a_third_witness_or_a_face_vote(bad):
    items = views()
    (a,d),(b,e) = items
    # Another foreground in each view. A contaminated provisional neighbour
    # must stay provisional and may never vote in this pair.
    items.extend([sample(cue,person='q',name='other'+str(cue),score=.2) for cue in (0,2)])
    extra,previous = sample(1,score=.41)
    items.append((extra,previous))
    rec = dict(scope='test',namespace='testing',scene='1',input_sha='source',side_pixels={'r0': -4, 'r2': 4})
    opts = {}
    if bad == 'reverse':
        items.reverse()
    if bad == 'duplicate':
        change(a,pixel_digest=b['id'])
    if bad == 'shot':
        change(a,view_shot=2)
    if bad == 'weak':
        a['score']=.39
    if bad == 'competing':
        items[2][0]['score']=.59
    if bad == 'face':
        b['face_person']='confirmed'
    if bad == 'second':
        rec['side_pixels']['r2']=3
    if bad == 'independent':
        opts['contact_birth_support']=3
    if bad == 'owner':
        d['person']='another'
    if bad == 'claimed':
        b['face']='unused'
    if bad == 'query':
        d['query_only_reason']='unverified'
    if bad == 'match':
        opts['match_threshold']=.68
    if bad == 'core':
        e.update(status='accepted')
    if bad == 'joint':
        extra['score']=.57
    if bad == 'limit':
        opts['min_support']=3
    if bad == 'missing':
        rec['side_pixels'].pop('r0')
    if bad == 'negative':
        opts['scene_match_bonus']=0.
    if bad == 'time':
        a['seconds']=b['seconds']
    if bad == 'conflict':
        a['_face_vector']=.2
    trial(items,record=rec,**opts)
    if bad in (None,'reverse'):
        for decision in (d,e):
            assert decision['person'] and decision['person']==d['person'] and decision['status']=='accepted'
            assert decision['role']=='auxiliary' and decision['reference_scope']=='scene'
            assert decision['mask_pair']['side_pixels']
            assert set(decision['mask_pair']['witness_ids'])=={'r0','r2'}
        assert previous['status']=='provisional'
        assert not b.get('face_person')
    else:
        assert not any(v.get('mask_pair',{}).get('side_pixels') for v in (d,e))


@pytest.mark.parametrize('bad',[None,'hidden','conflicted','borrowed','withheld','nose','eye','second',
                                'center','interrupted','query','owner','score','room','peer','overlap',
                                'corrupt','zero','accepted','foreign','support','mixed','no_box','invalid','other_center','two_ears'])
def test_visible_paths_are_verified_on_both_unclaimed_crops(bad):
    from stash_ai.recognition.foreground_contact_profile import collect
    (a,_),(b,_) = views()
    invalidate(a,4,bad)
    if bad == 'two_ears':
        g=json.loads(b['geometry'])
        g['keypoints'][3]=[115,76]
        g['pose_refinement']['support_indices'].append(3)
        b['geometry']=json.dumps(g)
    if bad == 'nose':
        invalidate(b,0,'hidden')
    if bad == 'eye':
        invalidate(b,1,'borrowed')
    if bad == 'query':
        change(a,query_only=True)
    if bad == 'peer':
        q=json.loads(b['quality'])
        q['quality']['contact_review']['peer_only_joints']=[4]
        b['quality']=json.dumps(q)
    if bad == 'overlap':
        change(b,unverified_box_peak=.2)
    if bad in ('score','foreign','support'):
        g=json.loads(a['geometry'])
        ref=g['pose_refinement']
        if bad=='score':
            ref['mask_score']=.71
        if bad=='support':
            ref['support_indices']=[6]
        if bad=='foreign':
            ref['foreign_prompt_hits']=1
        a['geometry']=json.dumps(g)
    with sqlite3.connect(':memory:') as db:
        db.execute('CREATE TABLE body_observations(scan,cue,face)')
        db.execute('CREATE TABLE body_quality_masks(observation,mask)')
        db.execute('CREATE TABLE observations(scan,cue,id,geometry,rejected)')
        for r in (a,b):
            pixels=np.ones((200,160),np.uint8)
            if bad=='other_center' and r is b:
                pixels[100:140,120:160]=0
                pixels[119:122,120:145]=1
                db.execute("INSERT INTO observations VALUES ('scene',2,'rival','[120,120,40,40]',NULL)")
            if bad=='interrupted' and r is a:
                pixels[91,:]=0
            if bad=='center' and r is b:
                pixels[66,95]=0
            g=json.loads(r['geometry'])
            g['pose_refinement']['mask_pixels']=int(pixels.sum())
            r['geometry']=json.dumps(g)
            packed=zlib.compress(np.packbits(pixels).tobytes())
            db.execute('INSERT INTO body_quality_masks VALUES (?,?)',
                       (r['id'],b'bad' if bad=='corrupt' else packed))
        box='[65,56,60,60]' if bad!='zero' else '[65,56,0,60]'
        if bad!='no_box':
            db.execute("INSERT INTO observations VALUES ('scene',2,'free',?,?)",
                       (box,None if bad=='accepted' else 'face_visibility_unmeasurable'))
        if bad=='second':
            db.execute("INSERT INTO observations VALUES ('scene',2,'other','[30,60,40,40]',NULL)")
        if bad=='mixed':
            db.execute("INSERT INTO observations VALUES ('scene',0,'other','[30,60,40,40]',NULL)")
        if bad=='invalid':
            db.execute("INSERT INTO observations VALUES ('scene',0,'other','[1,2]',NULL)")
        if bad=='owner':
            db.execute("INSERT INTO body_observations VALUES ('scene',2,'free')")
        result=collect(db,[a,b],200 if bad=='room' else 500000)
        assert (result=={'r0':-4,'r2':4}) == (bad is None)


def test_one_better_witness_vetoes_even_without_a_group():
    (a,d),(b,e)=views()
    items=[(a,d),(b,e),sample(0,person='q',name='q0',score=.1),sample(2,person='q',name='q2',score=.1)]
    other=sample(3,score=.1)
    other[0]['scores']={'r0':.8,'r2':.15}
    items.append(other)
    trial(items,record=dict(side_pixels={'r0':-4,'r2':4},scope='s',namespace='n',scene='1',input_sha='a'))
    assert not d.get('person') and not e.get('person')

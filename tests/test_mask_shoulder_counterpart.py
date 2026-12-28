"""One disputed shoulder must not veto an independently supported other side."""
import json
import sqlite3
import zlib

import numpy as np
import pytest

from stash_ai.recognition.contact_face_evidence import VERSION
from tests.test_foreground_identity import sample, trial, change


def examples():
    a, d = sample(0, person=None)
    b, e = sample(1)
    a.update(face='lost', face_rejected='face_visibility_unmeasurable', scores={'r1': .365})
    b.update(face='valid', face_rejected=None, _face_vector=.6)
    d.update(status='withheld', reason='body_anchor_keypoint_rules', attachment_blocker='no_eligible_core')
    e.update(reason='body_scene_core', role='anchor', independent_support=1)
    for r in (a, b):
        g = json.loads(r['geometry'])
        g.update(keypoints=[[150,130],[135,130],[165,130],[122,130],[175,130],
                            [212,205],[127,198]] + [[-1,-1]]*4 + [[186,326],[119,326]])
        ref = g['pose_refinement']
        ref.update(mask_pixels=330*380, separated=True, mask_score=.93,
                   support_indices=[3,4,6,11,12] if r is a else [0,1,2,3,4,5,6,11,12])
        r['geometry'] = json.dumps(g)
        change(r, source_gap=False, mask_overlap_peak=0., view_shot=r['cue'])
    v = json.loads(a['quality'])['quality']['contact_review']
    v.update(peer_only_joints=[5], signals=['joints_in_peer_mask'])
    change(a, contact_review=v)
    change(b, contact_face_evidence=dict(version=VERSION, confirmed=True,
                                         reason='same_frame_head_torso', face=b['face']))
    others = [sample(i, person='q', name='q'+str(i), score=.12) for i in range(2)]
    others[0][0]['scores'] = {'q1': .54}
    for r, decision in others:
        decision.update(status='accepted', reason='mask_pair_evidence', reference_scope='scene')
    return [(a,d),(b,e),*others]


@pytest.mark.parametrize('bad',[None,'reverse','duplicate','other_scan','same_cue','no_pixels',
                                'margin','peer','third','known','occupied','query','face','owner',
                                'protected','weak','single','moved','stronger','threshold','support'])
def test_counterpart_recovery_requires_two_distinct_clear_bodies(bad):
    items = examples()
    (a,d),(b,e),(u,_),(v,_) = items
    rec = dict(counterpart_pixels={'r0':6,'r1':0})
    opts = {}
    if bad == 'reverse':
        items.reverse()
    if bad == 'duplicate':
        change(b, pixel_digest=a['id'])
    if bad == 'other_scan':
        b['scan'] = 'another'
    if bad == 'same_cue':
        b['cue'] = 0
    if bad == 'no_pixels':
        rec['counterpart_pixels'].pop('r0')
    if bad == 'margin':
        a['scores']['q1'] = .31
    if bad == 'peer':
        u['scores']['q1'] = .30
    if bad == 'third':
        items.append(sample(0, name='y', person=None))
    if bad == 'known':
        a['face_person'] = 'known'
    if bad == 'occupied':
        rec['masked_face_claims'] = [(0,'p','f')]
    if bad == 'query':
        change(a, query_only=True)
    if bad == 'face':
        a.update(_face_vector=.7)
    if bad == 'owner':
        e.update(status='accepted')
    if bad == 'protected':
        rec['protected_turn_owners'] = ['p']
    if bad == 'weak':
        a['scores'][b['id']] = .35
    if bad == 'single':
        items.pop()
    if bad == 'moved':
        b['face'] = 'new'
    if bad == 'stronger':
        items.append(sample(3, name='candidate', person='v', score=.39))
    if bad == 'threshold':
        opts['match_threshold'] = .39
    if bad == 'support':
        opts['min_support'] = 3
    trial(items, record=rec, **opts)
    if bad in (None,'reverse'):
        for entry in (d,e):
            assert (entry['status'],entry['person'],entry['role']) == ('accepted','p','auxiliary')
            assert entry['reference_scope']=='scene' and entry['mask_pair']['visible_shoulder']==6
        assert a['face_rejected']=='face_visibility_unmeasurable'
    else:
        assert not any(entry.get('mask_pair',{}).get('visible_shoulder') for entry in (d,e))


@pytest.mark.parametrize('bad',[None,'island','nose','peer','invisible','third','core','corrupt','room','moved','borrowed'])
def test_shoulder_must_be_continuous_and_the_only_uncontested_side(bad):
    from stash_ai.recognition.foreground_counterpart import collect
    items = examples()
    a,b = (r for r,_ in items[:2])
    if bad == 'peer':
        g = json.loads(a['quality'])['quality']['contact_review']
        g.update(peer_only_joints=[5,6])
        change(a, contact_review=g)
    if bad == 'moved':
        a['face_rejected']='face_too_small'
    with sqlite3.connect(':memory:') as db:
        db.execute('CREATE TABLE body_quality_masks(observation,mask)')
        db.execute('CREATE TABLE observations(scan,cue,id,geometry,rejected)')
        for r in (a,b):
            g = json.loads(r['geometry'])
            bits = np.ones((380,330),dtype=np.uint8)
            if r is a:
                if bad == 'island':
                    bits[80,:]=0
                if bad == 'invisible':
                    g['keypoint_visibility'] = [1.]*17
                    g['keypoint_visibility'][6] = 0.
                if bad == 'borrowed':
                    g['pose_refinement']['temporal_prompts']=[[6,1]]
            if r is b and bad == 'nose':
                bits[50,70]=0
            if r is b and bad == 'core':
                bits[120,:]=0
            g['pose_refinement']['mask_pixels']=int(bits.sum())
            r['geometry']=json.dumps(g)
            packed=zlib.compress(np.packbits(bits).tobytes())
            db.execute('INSERT INTO body_quality_masks VALUES (?,?)',
                       (r['id'],b'bad' if bad=='corrupt' and r is a else packed))
            db.execute('INSERT INTO observations VALUES (?,?,?,?,?)',
                       ('scene',r['cue'],r['face'],'[110,90,80,80]',r['face_rejected']))
        if bad=='third':
            db.execute("INSERT INTO observations VALUES ('scene',0,'other','[200,140,80,80]',NULL)")
        found=collect(db,[r for r,_ in items],0 if bad=='room' else 10**7)
        assert bool(found.get('r0') and 'r1' in found)==(bad is None)


@pytest.mark.parametrize('bad',['owners','contested','excluded','digest','reused','guard','face','peer_guard'])
def test_unreliable_counterpart_cannot_support_a_match(bad, monkeypatch):
    from stash_ai.recognition.foreground_identity import Scene
    items = examples()
    (a,d),(b,e),(u,du),(v,dv) = items
    if bad == 'owners':
        du['person'] = 'another'
    if bad == 'contested':
        dv['contested_by'] = 'another'
    if bad == 'excluded':
        du['view_exclusion'] = 'conflict'
    if bad == 'digest':
        change(v, pixel_digest=None)
    if bad == 'reused':
        change(u, pixel_digest=a['id'])
    if bad == 'face':
        u['face_person'] = 'another'
    if bad in ('guard','peer_guard'):
        init = Scene.__init__
        def checked(self, *args, **kwargs):
            init(self, *args, **kwargs)
            self.guard.allows = lambda row, bank: row is not (v if bad=='peer_guard' else b)
        monkeypatch.setattr(Scene,'__init__',checked)
    trial(items,record=dict(counterpart_pixels={'r0':6,'r1':0}))
    assert all(v.get('status')!='accepted' for v in (d,e))

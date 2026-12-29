"""Withdrawing a contaminated provisional witness must not touch a clean anchor."""
import json
import sqlite3
import zlib

import numpy as np
import pytest

from tests.test_foreground_identity import sample, trial, change


def pending():
    items = [sample(0),sample(1)]
    for i,(r,d) in enumerate(items):
        r.update(face='face'+str(i),face_rejected='face_visibility_unmeasurable')
        d.update(contact_birth=dict(clean_support=0,required_clean_support=2,clean_witness_ids=[]))
    return items


@pytest.mark.parametrize('bad',[None,'reverse','both','blank','protected','accepted','confirmed','clean',
                                'independent','claim','face','query','reason','frozen','witness','anchor'])
def test_unexplained_second_head_cannot_seed_a_pending_body_pair(bad):
    items = pending()
    (a,d),(b,e) = items
    rec = dict(second_heads={'r0':.62})
    if bad == 'reverse':
        items.reverse()
    if bad == 'both':
        rec['second_heads']['r1']=.81
    if bad == 'blank':
        rec['second_heads'].clear()
    if bad == 'protected':
        rec['protected_turn_owners']=['p']
    if bad == 'accepted':
        e['status']='accepted'
    if bad == 'confirmed':
        b['face_person']='confirmed'
    if bad == 'clean':
        e['contact_birth']['clean_support']=1
    if bad == 'independent':
        e['contact_birth']['required_clean_support']=1
    if bad == 'claim':
        rec['masked_face_claims']=[(0,'p','f')]
    if bad == 'face':
        b['_face_vector']=.8
    if bad == 'query':
        e['query_only_reason']='separate'
    if bad == 'reason':
        e['reason']='body_scene_core'
    if bad == 'frozen':
        e['reference_scope']='scene'
    if bad == 'witness':
        e['contact_birth']['clean_witness_ids']=['other']
    if bad == 'anchor':
        e['role']='anchor'
    trial(items,record=rec)
    if bad in (None,'reverse','both'):
        assert d['reason']=='mask_unexplained_head'
        assert d['unexplained_face_fraction']==.62
        assert e['reason']==('mask_unexplained_head' if bad=='both' else 'contact_witness_withdrawn')
        for q in (d,e):
            assert q['status']=='withheld' and q['person'] is None
            assert q['previous_attempts'][-1]['reason']=='contact_birth_pending'
    else:
        assert all(q.get('reason') not in ('mask_unexplained_head','contact_witness_withdrawn') for q in (d,e))


@pytest.mark.parametrize('bad',[None,'no_signal','no_bitmap','truncated','no_room','one','same',
                                'center','area','owner','linked','independent','outside','invalid','overflow'])
def test_secondary_face_must_be_disjoint_and_occupy_the_same_foreground(bad):
    from stash_ai.recognition.foreground_second_head import collect
    (a,_),_ = pending()
    q=json.loads(a['quality'])['quality']
    if bad!='no_signal':
        q['contact_review']['signals']=['extra_head']
    change(a,contact_review=q['contact_review'])
    if bad=='independent':
        a['face_person']='other'
    if bad=='linked':
        a['face_rejected']=None
    g=json.loads(a['geometry'])
    g['bounds']=[0,0,200,200]
    mask=np.ones((200,200),np.uint8)
    if bad=='center':
        mask[125,110]=0
    if bad=='area':
        mask[100:120,90:130]=0
        mask[130:150,90:130]=0
    g['pose_refinement'].update(bounds=g['bounds'],mask_pixels=int(mask.sum()))
    a['geometry']=json.dumps(g)
    with sqlite3.connect(':memory:') as db:
        db.execute('CREATE TABLE body_quality_masks(observation,mask)')
        db.execute('CREATE TABLE observations(scan,cue,id,geometry)')
        if bad!='no_bitmap':
            packed=zlib.compress(np.packbits(mask).tobytes())
            db.execute('INSERT INTO body_quality_masks VALUES (?,?)',
                       (a['id'],packed[:-2] if bad=='truncated' else packed))
        db.execute("INSERT INTO observations VALUES ('scene',0,?,'[80,20,50,45]')",
                   ('elsewhere' if bad=='owner' else a['face'],))
        if bad!='one':
            box={'same':'[92,30,40,50]','outside':'[300,30,40,50]','invalid':'[1,2]'}.get(bad,'[90,100,40,50]')
            db.execute("INSERT INTO observations VALUES ('scene',0,'extra',?)",(box,))
        if bad=='overflow':
            for i in range(15):
                db.execute("INSERT INTO observations VALUES ('scene',0,?,'[210,10,5,5]')",(str(i),))
        result=collect(db,[a],100 if bad=='no_room' else 500000)
        assert result==({'r0':1.} if bad is None else {})


def test_failed_witness_is_explained_and_traceable():
    from stash_ai.recognition.assignment_explanation import body
    items=pending()
    proof=trial(items,record=dict(second_heads={'r0':.8}))['r1']
    info=body(proof,linked_face=None,role='auxiliary',status='withheld',
              policy='test',current=True,merges={},target=None)['decisions'][0]
    assert 'second face' in info['summary']
    assert info['references'][0]['observation']=='r0'

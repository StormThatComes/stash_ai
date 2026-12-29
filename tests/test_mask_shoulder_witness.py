"""One independent cropped shoulder can confirm a pair without training a face."""
import json

import pytest

from tests.helpers.mask_point import invalidate

from tests.test_foreground_identity import sample, trial, change


@pytest.mark.parametrize('bad',[None,'reversed','duplicate','rival','claimed','query','weak','wrong',
                                'no-mask','occupied','face','hold','late','same','two','policy'])
def test_half_visible_head_and_shoulder(bad):
    a,d = sample(0,person=None)
    d.update(status='withheld',reason='body_anchor_keypoint_rules',attachment_blocker='no_eligible_core')
    b,u = sample(1)
    c,v = sample(2)
    a.update(scores={b['id']:.52,c['id']:.55})
    b.update(_face_vector=.6,scores={c['id']:.39})
    items = [(a,d),(b,u),(c,v)]
    for i,(r,_) in enumerate(items):
        r.update(face='f'+r['id'],face_rejected=None if i==1 else 'face_visibility_unmeasurable')
        g=json.loads(r['geometry'])
        g['pose_refinement'].update(separated=i==1, mask_score=.92,
                                    support_indices=[1,2,3,4,5]+([6,11] if i else []))
        r['geometry']=json.dumps(g)
        change(r,source_gap=False,mask_overlap_peak=0.,overlap=0.)
    rec=dict(shoulder_pixels={r['id']:('partial' if r is a else 'full') for r,_ in items})
    if bad=='reversed':
        items.reverse()
    if bad=='duplicate':
        change(c,pixel_digest=a['id'])
    if bad=='rival':
        items.append(sample(2,name='other',score=.5,person='q'))
    if bad=='claimed':
        a['face_person']='confirmed'
    if bad=='query':
        change(b,query_only=True)
    if bad=='weak':
        a['scores'][b['id']]=.32
    if bad=='wrong':
        v.update(person='different')
    if bad=='no-mask':
        del rec['shoulder_pixels'][a['id']]
    if bad=='occupied':
        rec['masked_face_claims']=[(0,'p','f')]
    if bad=='face':
        c.update(_face_vector=.6,face_rejected=None)
    if bad=='hold':
        d.update(contested_by='other')
    if bad=='late':
        c['seconds']=9
    if bad=='same':
        b['seconds']=a['seconds']
    if bad=='two':
        items.append(sample(0,person=None,name='second'))
        rec['shoulder_pixels']['second']='partial'
    out=trial(items,record=rec,contact_birth_support=3 if bad=='policy' else 2)
    if bad in (None,'reversed'):
        assert all(r['person']=='p' and r['reason']=='mask_pair_evidence'
                   and r['reference_scope']=='scene' and r['role']=='auxiliary' for r in out.values())
        assert out['r0']['mask_pair']['partial_shoulder']
        assert not any('face_person' in q for q in out.values())
    else:
        assert all(not r.get('mask_pair',{}).get('partial_shoulder') for r in out.values())


@pytest.mark.parametrize('bad',[None,'held','crop','missing','budget','eyes','rival','untested','touch',
                                'conflicted','borrowed','hidden','withheld'])
def test_boundary_shoulder_must_be_measured_in_the_original_mask(bad):
    import sqlite3
    from contextlib import closing
    from tests.test_mask_pair_pixels import retained_pair
    from stash_ai.recognition.foreground_shoulder import collect
    with closing(sqlite3.connect(':memory:')) as db:
        db.execute('CREATE TABLE observations(scan,cue,id,geometry)')
        items,_ = retained_pair(db, 'missing' if bad=='missing' else None)
        first = items[0][0]
        third = dict(first,id='r2',cue=2)
        db.execute("INSERT INTO body_quality_masks SELECT 'r2',mask FROM body_quality_masks WHERE observation='r0'")
        rows = [first,items[1][0],third]
        for i,r in enumerate(rows):
            r.update(face='f'+r['id'],face_rejected='poor' if not i else None)
            db.execute("INSERT INTO observations VALUES ('scene',?,?,'[10,10,20,20]')",(i,r['face']))
            g = json.loads(r['geometry'])
            g['keypoints'] += [[17,17]]*10
            if not i:
                g['pose_refinement']['support_indices']=[1,2,3,4,5]
                if bad=='held':
                    r['face_person']='confirmed'
                if bad=='eyes':
                    g['keypoints'][1]=[80,20]
                if bad=='crop':
                    g['keypoints'][5]=[88,34]
            r['geometry']=json.dumps(g)

            if not i:
                invalidate(r, 1, bad)
            change(r,mask_overlap_peak=0.,overlap=0.,unverified_box_peak=0.,pixel_digest=r['id'])
        if bad=='rival':
            db.execute("INSERT INTO observations VALUES ('scene',0,'other','[31,31,20,20]')")
        if bad=='untested':
            change(first,mask_overlap_peak=None)
        if bad=='touch':
            change(first,overlap=.1)
        result=collect(db,rows,1 if bad=='budget' else 1_000_000)
        assert (len(result)==3) is (bad is None)

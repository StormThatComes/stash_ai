"""Verify the same visible side of two incomplete bodies in their own masks."""
from itertools import combinations
import json
import math

import numpy as np

from .body_identity import independent, quality
from .face_pose_points import pose_points
from .foreground_clock import ordered
from .foreground_identity import evidence
from .foreground_motion import frame_distance
from .foreground_occupancy import _read_mask, _measured_crop
from .foreground_scenes import writable


def side(row):
    d = row['proof']
    if (row.get('face_person') or row.get('_face_vector') is not None or not row['selected']
            or d.get('global_merge') or d.get('reference_scope') or d.get('contested_by')):
        return
    if row.get('person'):
        if (row['status']!='provisional' or d.get('reason') not in ('contact_birth_pending','body_scene_core')
                or not row.get('face') or not row.get('face_rejected')):
            return
    elif (row.get('face') or row['status']!='withheld' or d.get('reason')!='body_anchor_keypoint_rules'
          or d.get('attachment_blocker')!='no_eligible_core'):
        return
    m = evidence(row)
    if (not m or not m['frame'] or m['head']!=1 or m['torso']!=3
            or not row.get('person') and not m['separated']):
        return
    q = quality(row)
    review = q['contact_review']
    if (q.get('source_gap') is not False or q.get('mask_overlap_peak')!=0 or not q.get('pixel_digest')
            or review.get('signals') or review.get('unresolved_peer_overlap') or review.get('peer_head_hits')
            or review.get('peer_only_joints') or (review.get('peers') or {}).get('max_peer_core_hits')):
        return
    ref = json.loads(row['geometry'])['pose_refinement']
    if (ref.get('mask_score') or 0.) < .85:
        return
    for shoulder in (5,6):
        if {shoulder-2,shoulder,11,12} <= set(ref['support_indices']):
            return shoulder


def measured(db, row, shoulder, room):
    pose = json.loads(row['geometry'])
    ref = pose['pose_refinement']
    if not _measured_crop(pose,ref):
        return False
    x,y,u,v = ref['bounds']
    if 2048+3*(u-x)*(v-y) > room:
        return False
    mask = _read_mask(db,(row,ref,None))
    if not mask:
        return False
    points = pose.get('keypoints') or []
    indices = [shoulder-2,shoulder,11,12]
    if len(points)<=12 or any(not isinstance(points[i],list) or len(points[i])<2
            or any(type(a) not in (int,float) or not math.isfinite(a) for a in points[i][:2]) for i in indices):
        return False
    original = pose_points(pose)
    if not set(indices) <= original.keys():
        return False
    coords = np.array([original[i] for i in indices])
    if not ((coords >= [x,y]) & (coords < [u,v])).all():
        return False
    bits = mask[1]
    for first,last in ((0,1),(1,2),(1,3),(2,3)):
        a,b = coords[[first,last]] - [x,y]
        if np.linalg.norm(a-b)<6 or not bits[tuple(np.linspace(a,b,25).astype(int).T[::-1])].all():
            return False
    cue = row['cue'] - row.get('scene_offset',0)
    found = False
    for i,(oid,raw,rejected) in enumerate(db.execute(
            "SELECT id,geometry,rejected FROM observations WHERE scan=? AND cue=? LIMIT 33",
            (row['scan'],cue))):
        box = json.loads(raw)
        if (i>=32 or not isinstance(box,list) or len(box)<4
                or not all(type(a) in (float,int) and math.isfinite(a) for a in box[:4])):
            return False
        l,t,w,h = map(round, box[:4])
        if min(w,h)<=0:
            return False
        area = bits[max(0,t-y):max(0,t+h-y),max(0,l-x):max(0,l+w-x)]
        hit = float(area.sum())/(w*h)
        if row.get('face') and oid==row['face']:
            if not rejected or hit<.8 or not (l<=coords[0,0]<l+w and t<=coords[0,1]<t+h):
                return False
            found=True
        elif hit>=.15:
            # Partial background detections below both hips cannot establish
            # head ownership. A live or majority-covered face always vetoes.
            if not rejected or hit>=.5 or t<=max(coords[2:,1]):
                return False
    return found == bool(row.get('face'))


def verify(db,scene,a,b,room):
    cfg = scene.settings
    if (b['cue']!=a['cue']+1 or not ordered(a,b) or not 0 < b['seconds']-a['seconds'] <= 3
            or frame_distance(a,b)>10 or len(independent([a,b],cfg))!=2
            or not scene.eligible(a) or not scene.eligible(b)):
        return
    root,query = (a,b) if a.get('person') else (b,a)
    owner = root.get('person')
    if not owner or query.get('person') or len(scene.groups[owner])!=1 or not writable(db,owner,root['scan']):
        return
    sizes = [scene.mask(r)['pixels'] for r in (a,b)]
    direct = scene.score(a,b)
    margin = max(.1,2*scene.margin)
    gap = direct-max(scene.rival(a,b),scene.rival(b,a))
    if (max(sizes)>1.6*min(sizes) or direct < max(.5, scene.floor+margin)
            or gap < max(.2,2*scene.margin)):
        return
    for cue,group in scene.by_cue.items():
        if cue in (a['cue'],b['cue']):
            continue
        for other in group:
            rival = max(scene.score(r,other) for r in (a,b))
            if rival < direct-margin:
                continue
            # A different group must be independently much stronger. Never
            # let this match borrow a simultaneous athlete's body to train on.
            peers = [r for r in scene.groups.get(other.get('person'),()) if r['cue']!=cue]
            if not any(scene.score(r,other)>=max(.7,rival+.2) for r in peers):
                return
    shoulder = side(a)
    if shoulder and shoulder==side(b) and all(measured(db,r,shoulder,room) for r in (a,b)):
        return owner,dict(profile_side=shoulder,score=direct,margin=gap,witness_ids=[a['id'],b['id']])


def plans(db, fragments, settings, scores, guard, room):
    from .foreground_fragments import context_for, proposal
    if (not settings.get('scene_match_bonus') or max(settings['contact_birth_support'],settings['min_support'])>2
            or settings['contact_max_cues']<2 or room<=0):
        return
    parts = [f for f in fragments if f[0]['selected'] and any(side(r) for r in f[1])]
    for size in (1,2):
        for selected in combinations(parts,size):
            ordered_parts = sorted(selected,key=lambda p:min(r['seconds'] for r in p[1]))
            ctx = context_for(ordered_parts,settings,scores,guard)
            if not ctx:
                continue
            scene = ctx[0]
            eligible = {cue:[r for r in group if side(r)] for cue,group in scene.by_cue.items()}
            for cue,group in eligible.items():
                nxt = eligible.get(cue+1,())
                if len(group)!=1 or len(nxt)!=1:
                    continue
                a,b = group[0],nxt[0]
                if (a['scan']!=b['scan'])!=(size==2):
                    continue
                if result := verify(db,scene,a,b,room):
                    owner,proof = result
                    if plan := proposal(db,scene,'mask_body_pair',[(owner,[a,b])],proof):
                        yield plan

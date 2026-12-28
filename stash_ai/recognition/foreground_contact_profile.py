"""Confirm local body evidence across distinct views of cropped profiles."""
import json
import math
import uuid

from .body_identity import independent, quality
from .body_origins import physical_key
from .face_pose_points import pose_points
from .foreground_identity import accept
from .foreground_occupancy import _read_mask, _measured_crop
from .foreground_small_profile import _region, connected
from .mask_usage import uses


REJECTION = 'face_visibility_unmeasurable'


def _side(db, r, room):
    if r.get('rejected') or r.get('face_person') or r.get('_face_vector') is not None or r.get('face'):
        return
    q = quality(r)
    v = q.get('contact_review') or {}
    stages = v.get('stages') or {}
    if (q.get('source_gap') is not False or q.get('mask_overlap_peak') != 0
            or not q.get('pixel_digest') or not q.get('frame_size') or q.get('view_shot') is None
            or q.get('collection_failures') or q.get('query_only')
            or any(q.get(k) is None or not 0 <= q[k] <= .1 for k in ('unverified_box_peak','overlap'))
            or not stages.get('validated') or not stages.get('final_mask')
            or v.get('risk') == 'corroborated' or v.get('peer_head_hits')
            or set(v.get('signals',())) - {'incomplete_close_view'}
            or v.get('peer_only_joints') or v.get('unresolved_peer_overlap')
            or (v.get('peers') or {}).get('max_peer_core_hits')):
        return
    g = json.loads(r['geometry'])
    ref = g.get('pose_refinement') or {}
    if (not uses(g, 'contact_confirmation') or not ref.get('mask_valid')
            or ref.get('mask_conflict') or ref.get('foreign_prompt_hits')
            or not _measured_crop(g,ref) or not (ref.get('mask_score') or 0.) >= .8):
        return
    x,y,u,b = ref['bounds']
    w,h = q['frame_size']
    if (not 0 <= x < u <= w or not 0 <= y < b <= h or room < 4096 + 3*(u-x)*(b-y)
            or ref['mask_pixels'] < .05*w*h):
        return
    points = pose_points(g)
    visible = set(ref.get('support_indices',())) & points.keys()
    sides = [i for i in (3,4) if {i,i+2} <= visible]
    if len(sides) != 1 or len(visible & {3,4}) != 1 or len(visible & {5,6}) != 1:
        return
    mask = _read_mask(db,(r,ref,None))
    if not mask:
        return
    box,bits = mask
    ear, = sides
    head, shoulder = points[ear], points[ear+2]
    if not visible & {0,1,2}:
        # A cropped rear view cannot contain a second head. Reject even
        # a small face inside the mask. Only peripheral box overlap is allowed.
        if (math.dist(head,shoulder) < .1*min(w,h)
                or not connected(box,bits,head,shoulder)):
            return
        for n,(raw,) in enumerate(db.execute(
                "SELECT geometry FROM observations WHERE scan=? AND cue=? LIMIT 17",
                (r['scan'],r['cue']))):
            data = json.loads(raw)
            if (n==16 or not isinstance(data,list) or len(data)<4
                    or any(type(k) not in (int,float) or not math.isfinite(k) for k in data[:4])):
                return
            l,t,width,height = map(round,data[:4])
            cx,cy = l+width//2,t+height//2
            area = bits[max(0,t-y):max(0,t+height-y),max(0,l-x):max(0,l+width-x)]
            if (min(width,height)<=0 or area.sum() >= .25*width*height
                    or (x<=cx<u and y<=cy<b and bits[cy-y,cx-x])):
                return
        return -ear
    if not {0,1,2} <= visible or v.get('signals'):
        return
    landmarks = [points[i] for i in (0,1,2)]
    region = _region(db,r,box,bits,rejection=REJECTION,inside=landmarks)
    if not region:
        return
    (a,b,scale), oid = region
    if (math.dist((a,b),head) > scale or not .5*scale <= math.dist(head,shoulder) <= 2.5*scale
            or not connected(box,bits,head,(a,b),shoulder,*landmarks)):
        return
    if db.execute(
            "SELECT 1 FROM body_observations WHERE scan=? AND cue=? AND face=? LIMIT 1",
            (r['scan'],r['cue'],oid)).fetchone():
        return
    return ear


def collect(db, rows, room):
    if room <= 0 or len(rows) > 64:
        return {}
    # Negative ear index denotes the rear view, positive the face-box check.
    return {r['id']: side for r in rows if (side := _side(db,r,room))}


def confirm(scene,record):
    pixels = record.get('side_pixels')
    cfg = scene.settings
    if (not pixels or len(pixels)<2 or not cfg.get('scene_match_bonus')
            or max(cfg['min_support'], cfg['contact_birth_support'])>2
            or len(scene.by_cue)>scene.window):
        return
    rows = [r for g in scene.by_cue.values() for r in g]
    valid = []
    for r in rows:
        d = scene.decisions[r['id']]
        if (r['id'] in pixels and scene.unclaimed(r) and len(scene.by_cue[r['cue']])>1
                and r.get('_face_vector') is None and not r.get('face') and not d.get('person')
                and d.get('status')=='withheld' and d.get('reason')=='body_anchor_keypoint_rules'
                and d.get('attachment_blocker')=='no_eligible_core'):
            valid.append(r)
    if len(valid)>16:
        return
    plans = []
    for a in valid:
        if pixels[a['id']]>=0:
            continue
        for b in valid:
            if (pixels[b['id']]!=-pixels[a['id']] or a['scan']!=b['scan']
                    or a['cue']==b['cue'] or a['seconds']==b['seconds']
                    or len(independent([a,b],cfg))!=2):
                continue
            x,y = quality(a),quality(b)
            if x.get('frame_size')!=y.get('frame_size') or x.get('view_shot')==y.get('view_shot'):
                continue
            value = scene.score(a,b)
            margin = max(.1,2*scene.margin)
            if not math.isfinite(value) or value < max(.6,scene.floor+margin):
                continue
            ids = [a['id'],b['id']]
            # Every retained body competes. A single high similarity is
            # weaker evidence than a rival matching both independent views.
            gaps = [(value-scene.score(a,r),value-scene.score(b,r),r['cue']) for r in rows
                    if r['id'] not in ids]
            if any(not (math.isfinite(i) and math.isfinite(j) and min(i,j)>=scene.margin and max(i,j)>=margin
                        and (c not in (a['cue'],b['cue']) or min(i,j)>=margin)) for i,j,c in gaps):
                continue
            if scene.guard.allows(a,[b]) and scene.guard.allows(b,[a]):
                plans.append((a,b,dict(side_pixels=True,score=value,witness_ids=ids,
                                       margin=min(min(i,j) for i,j,_ in gaps),
                                       joint_margin=min(max(i,j) for i,j,_ in gaps))))
    if len(plans)==1:
        a,b,proof = plans[0]
        owner = str(uuid.uuid5(uuid.NAMESPACE_URL,'masked-track:'+physical_key(record,a)))
        if (owner in scene.groups or owner in scene.protected
                or any((r['cue'],owner) in scene.reserved for r in (a,b))):
            return
        for row in (a,b):
            accept(scene.decisions[row['id']],owner,'mask_pair_evidence',mask_pair=proof)

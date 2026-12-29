"""Stop a two-body provisional contact group relying on a second head."""
import json
import math

from .body_identity import quality
from .foreground_identity import change
from .foreground_occupancy import _read_mask, _measured_crop
from .mask_usage import uses


def _fraction(db, r, room):
    q = quality(r)
    if (r.get('face_person') or not r.get('face') or not r.get('face_rejected')
            or r.get('_face_vector') is not None or r.get('rejected')
            or 'extra_head' not in (q.get('contact_review') or {}).get('signals',())):
        return
    pose = json.loads(r['geometry'])
    ref = pose.get('pose_refinement') or {}
    if (not uses(pose,'contact_confirmation') or not ref.get('mask_valid')
            or not _measured_crop(pose,ref)):
        return
    x,y,u,v = ref['bounds']
    if room < 4096 + 3*(u-x)*(v-y):
        return
    decoded = _read_mask(db,(r,ref,None))
    if not decoded:
        return
    _, bits = decoded
    own, others = None, []
    for i,(oid,raw) in enumerate(db.execute(
            "SELECT id,geometry FROM observations WHERE scan=? AND cue=? LIMIT 17",
            (r['scan'],r['cue']))):
        data = json.loads(raw)
        if (i==16 or not isinstance(data,list) or len(data)<4
                or any(type(a) not in (int,float) or not math.isfinite(a) for a in data[:4])):
            return
        l,t,w,h = map(round,data[:4])
        cx,cy = l+w//2,t+h//2
        if w<=0 or h<=0 or not (x<=cx<u and y<=cy<v and bits[cy-y,cx-x]):
            continue
        area = bits[max(0,t-y):max(0,t+h-y),max(0,l-x):max(0,l+w-x)]
        cover = float(area.sum())/(w*h)
        if cover >= .5:
            box = (l,t,l+w,t+h)
            if oid == r['face']:
                own = box
            else:
                others.append((box,cover))
    if own:
        # Overlapping detections could describe the same head.
        l,t,a,b = own
        return max((cover for (i,j,k,m),cover in others
                    if k<=l or m<=t or i>=a or j>=b),default=None)


def collect(db,rows,room):
    if room <= 0:
        return {}
    return {r['id']: value for r in rows if (value:=_fraction(db,r,room)) is not None}


def withdraw(scene,heads):
    if not heads:
        return
    for owner, group in scene.groups.items():
        bad = [r['id'] for r in group if r['id'] in heads]
        if len(group)!=2 or owner in scene.protected or not bad:
            continue
        for r in group:
            d = scene.decisions[r['id']]
            birth = d.get('contact_birth') or {}
            if (not scene.unclaimed(r) or (r['cue'],owner) in scene.reserved
                    or r.get('face_anchor') or r.get('_face_vector') is not None
                    or d.get('person')!=owner or d.get('status')!='provisional'
                    or d.get('role')!='auxiliary' or d.get('reference_scope')
                    or d.get('reason')!='contact_birth_pending' or birth.get('clean_support')!=0
                    or birth.get('clean_witness_ids') or (birth.get('required_clean_support') or 0)<2):
                break
        else:
            # One clean-looking view cannot corroborate itself. Keep both
            # measurements available for subsequent independent comparisons.
            for r in group:
                d = scene.decisions[r['id']]
                if r['id'] in heads:
                    change(d,None,'mask_unexplained_head',status='withheld',
                           unexplained_face_fraction=heads[r['id']])
                else:
                    change(d,None,'contact_witness_withdrawn',status='withheld',
                           witness_ids=sorted(bad))

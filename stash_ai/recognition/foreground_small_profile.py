"""Small profiles seen twice. Rejected faces supply geometry only."""
import json
import math

from .body_identity import independent, quality
from .face_pose_points import pose_points
from .foreground_identity import accept, evidence
from .foreground_occupancy import _measured_crop, _read_mask


def connected(box, bits, head, *endpoints):
    x,y,u,v = box
    # A large intersection can belong to a disjoint island. Check both
    # segments at pixel resolution, including the face centre and shoulder.
    left, top = map(round, head)
    for endpoint in endpoints:
        right, bottom = map(round, endpoint)
        if not (x <= left < u and y <= top < v and x <= right < u and y <= bottom < v):
            return False
        dx, dy = right-left, bottom-top
        steps = max(1, abs(dx), abs(dy))
        for i in range(steps+1):
            col = left + (dx*i + steps//2)//steps
            line = top + (dy*i + steps//2)//steps
            if not bits[line-y,col-x]:
                return False
    return True


def _region(db, row, box, bits, *, rejection='face_too_small', inside=()):
    x,y,_,_ = box
    found = None
    # Require exactly one specified rejection in the silhouette. No other
    # face may occupy it or already own the unlinked target.
    for i,(oid,raw,reason) in enumerate(db.execute(
            "SELECT id,geometry,rejected FROM observations WHERE scan=? AND cue=? LIMIT 17",
            (row['scan'], row['cue'] - row.get('scene_offset', 0)))):
        value = json.loads(raw)
        if (i == 16 or not isinstance(value,list) or len(value)<4 or
                any(type(v) not in (int,float) or not math.isfinite(v) for v in value[:4])):
            return
        a,b,w,h = map(round,value[:4])
        if min(w,h) <= 0:
            return
        area = bits[max(0,b-y):max(0,b+h-y), max(0,a-x):max(0,a+w-x)]
        overlap = float(area.sum()) / (w*h)
        if overlap < .15:
            # Even a thin protrusion may claim a neighbouring face centre.
            cx,cy = a+w//2-x,b+h//2-y
            if 0 <= cx < bits.shape[1] and 0 <= cy < bits.shape[0] and bits[cy,cx]:
                return
            continue
        if (found or overlap < .8 or reason != rejection
                or any(not (a <= l < a+w and b <= t < b+h) for l,t in inside)
                or (row.get('face') and oid != row['face'])):
            return
        found = (a+w/2, b+h/2, max(w,h)), oid
    if found:
        return found


def _side(db, row, room):
    q = quality(row)
    v = q.get('contact_review') or {}
    if (row.get('face_person') or not q.get('pixel_digest') or not q.get('frame_size')
            or q.get('border_edges') != 0 or q.get('source_gap') is not False
            or q.get('overlap') != 0 or q.get('mask_overlap_peak') or q.get('unverified_box_peak')
            or v.get('unresolved_peer_overlap') or v.get('peer_head_hits')
            or (v.get('peers') or {}).get('max_peer_core_hits')
            or set(v.get('signals',())) - {'joints_in_peer_mask'}
            or set(v.get('peer_only_joints',())) & {0,1,2,3,4,5,6,11,12}):
        return
    mask = evidence(row)
    if (not mask or not mask['head'] or q.get('box_overlap') is None
            or (q['box_overlap'] and not (mask['separated'] and q.get('mask_overlap_peak') == 0))):
        return
    g = json.loads(row['geometry'])
    ref = g['pose_refinement']
    if not _measured_crop(g,ref):
        return
    x,y,u,v = g['bounds']
    if room < 4096 + 3*(u-x)*(v-y):
        return
    pts = pose_points(g)
    support = set(ref['support_indices']) & pts.keys()
    sides = [ear for ear in (3,4) if {ear,ear+2} <= support]
    if len(sides) != 1 or (row.get('face') and not {5,6} <= support):
        return
    decoded = _read_mask(db,(row,ref,None))
    if not decoded:
        return
    box,bits = decoded
    region = _region(db,row,box,bits)
    if not region:
        return
    (a,b,scale), oid = region
    ear, = sides
    head, shoulder = pts[ear], pts[ear+2]
    if (math.dist((a,b),head) > scale or not .5*scale <= math.dist(head,shoulder) <= 2.5*scale):
        return
    if not connected(box, bits, head, (a,b), shoulder):
        return
    if not row.get('face') and db.execute(
            "SELECT 1 FROM body_observations WHERE scan=? AND cue=? AND face=? LIMIT 1",
            (row['scan'], row['cue'] - row.get('scene_offset', 0), oid)).fetchone():
        return
    if row.get('face'):
        l,t = map(round,pts[5 if ear==4 else 6])
        if not (x <= l < u and y <= t < v and bits[t-y,l-x]):
            return
    return ear,oid


def collect(db, rows, room):
    if room <= 0 or len(rows) > 64 or not any(r.get('face_rejected')=='face_too_small' for r in rows):
        return {}
    claimed = {r['face'] for r in rows if r.get('face')}
    result = {}
    seen = set()
    for r in rows:
        if r.get('face') and r.get('face_rejected') != 'face_too_small':
            continue
        view = _side(db,r,room)
        if view:
            ear,oid = view
            if oid in seen or (oid in claimed and oid != r.get('face')):
                return {}
            result[r['id']] = ear
            seen.add(oid)
    return result


def _pairs(scene, pixels, *, cut=False):
    cfg = scene.settings
    if (not pixels or not cfg.get('scene_match_bonus') or len(scene.by_cue) > scene.window
            or max(cfg['min_support'], cfg['contact_birth_support']) > 2):
        return
    rows = [r for g in scene.by_cue.values() for r in g]
    valid = [r for r in rows if r['id'] in pixels and scene.eligible(r)]
    for a in valid:
        d = scene.decisions[a['id']]
        owner = d.get('person')
        if (not owner or owner in scene.protected or len(scene.groups[owner]) != 1
                or a.get('face_rejected') != 'face_too_small' or not a.get('face')
                or d.get('reason') != 'body_scene_core' or d.get('role') != 'anchor'
                or d.get('status') != 'provisional' or d.get('reference_scope')):
            continue
        for b in valid:
            e = scene.decisions[b['id']]
            if (b.get('face') or e.get('person') or e.get('status') != 'withheld'
                    or e.get('reason') != 'body_anchor_keypoint_rules'
                    or e.get('attachment_blocker') != 'no_eligible_core'
                    or pixels[a['id']] != pixels[b['id']] or (a['scan'] != b['scan']) != cut
                    or abs(a['cue']-b['cue']) != 1 or not 0 < abs(a['seconds']-b['seconds']) <= 3
                    or any((r['cue'],owner) in scene.reserved for r in (a,b))
                    or len(independent([a,b],cfg)) != 2):
                continue
            x,y = scene.mask(a),scene.mask(b)
            if (not y['separated'] or not x['frame'] or x['frame']!=y['frame']
                    or (not cut and (x['shot'] is None or x['shot'] != y['shot']))
                    or max(x['pixels'],y['pixels']) > 1.25*min(x['pixels'],y['pixels'])):
                continue
            if cut:
                from .foreground_clock import ordered
                from .foreground_motion import signature
                from .cue_continuity import continuous
                u,v = sorted((a,b),key=lambda r:r['cue'])
                if (not a.get('selected') or not b.get('selected') or not ordered(u,v)
                        or not signature(a) or not signature(b)
                        or not continuous(quality(a)['frame_signature'], quality(b)['frame_signature'])):
                    continue
            value = scene.score(a,b)
            if not math.isfinite(value) or value < max(.7,scene.floor+.2):
                continue
            # Every other body in the scan competes, including those without a usable mask.
            ids = [a['id'],b['id']]
            rival = max((scene.score(u,r) for u in (a,b) for r in rows if r['id'] not in ids),default=-1.)
            if (value-rival >= max(.2,2*scene.margin) and scene.guard.allows(a,[b])
                    and scene.guard.allows(b,[a])):
                proof = dict(profile_pixels=True,score=value,margin=value-rival,witness_ids=ids)
                yield owner, a, b, proof


def confirm(scene, pixels):
    for owner,a,b,proof in _pairs(scene,pixels):
        for r in (a,b):
            accept(scene.decisions[r['id']],owner,'mask_pair_evidence',mask_pair=proof)


def boundary(db, scene, start, end, room):
    from .foreground_scenes import writable
    rows = scene.by_cue[start]+scene.by_cue[end]
    if not any(r.get('face_rejected')=='face_too_small' for r in rows):
        return
    pixels = collect(db,rows,room)
    for owner,a,b,proof in _pairs(scene,pixels,cut=True):
        if writable(db,owner,a['scan']):
            yield 'mask_pixel_return', [(owner,[a,b])], proof

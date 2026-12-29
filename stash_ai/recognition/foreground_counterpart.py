"""Recheck one occluded shoulder against a clean view and the co-present body."""
import json

from .body_identity import independent, quality
from .contact_face_evidence import retained
from .face_pose_points import pose_points
from .foreground_identity import accept, evidence
from .foreground_occupancy import _read_mask, _measured_crop
from .foreground_small_profile import _region, connected


def _side(row):
    """0 for the complete view, otherwise the shoulder opposite the disputed side."""
    if not row.get('face') or row.get('face_person') or row.get('_contact_correction'):
        return
    q = quality(row)
    mask = evidence(row)
    if (not mask or not mask['separated'] or not mask['frame'] or not q.get('pixel_digest')
            or q.get('source_gap') is not False or q.get('mask_overlap_peak') != 0
            or q.get('unverified_box_peak')):
        return
    v = q['contact_review']
    if (v.get('peer_head_hits') or v.get('unresolved_peer_overlap')
            or (v.get('peers') or {}).get('max_peer_core_hits')):
        return
    peer = set(v.get('peer_only_joints', ()))
    if row.get('face_rejected') == 'face_visibility_unmeasurable':
        if (peer in ({5}, {6}) and set(v.get('signals', ())) == {'joints_in_peer_mask'}
                and mask['torso'] == 3 and row.get('_face_vector') is None):
            return 11 - next(iter(peer))
    elif not peer and not v.get('signals') and not row.get('face_rejected') and mask['torso'] == 4:
        link = retained(row, q)
        if link.get('confirmed') and link.get('reason') == 'same_frame_head_torso':
            return 0


def _pixels(db, row, side, room):
    g = json.loads(row['geometry'])
    ref = g['pose_refinement']
    if not _measured_crop(g, ref) or not (ref.get('mask_score') or 0.) >= .9:
        return False
    x,y,u,v = ref['bounds']
    if room < 4096 + 3*(u-x)*(v-y):
        return False
    points = pose_points(g)
    visible = points.keys() & set(ref.get('support_indices', ()))
    needed = {3,4,side,11,12} if side else {0,1,2,3,4,5,6,11,12}
    if not needed <= visible or (side and 11-side in visible):
        return False
    mask = _read_mask(db, (row,ref,None))
    if not mask:
        return False
    box,bits = mask
    inside = () if side else [points[i] for i in range(3)]
    region = _region(db,row,box,bits,rejection=row.get('face_rejected'),inside=inside)
    if not region:
        return False
    center = region[0][:2]
    # Do not use any face vector or the contested joint as supporting evidence.
    if not connected(box,bits,center,points[3],points[4],*inside):
        return False
    return any(connected(box,bits,points[i],center,points[11],points[12])
               for i in ([side] if side else [5,6]))


def collect(db, rows, room):
    if room <= 0 or len(rows) > 64:
        return {}
    candidates = [(r,side) for r in rows if (side := _side(r)) is not None]
    if len(candidates) != 2 or sum(bool(side) for _,side in candidates) != 1:
        return {}
    return {r['id']: side for r,side in candidates if _pixels(db,r,side,room)}


def confirm(scene, pixels):
    cfg = scene.settings
    if (not pixels or len(pixels) != 2 or not cfg.get('scene_match_bonus')
            or max(cfg['min_support'], cfg['contact_birth_support']) > 2
            or len(scene.by_cue) > scene.window):
        return
    rows = [r for g in scene.by_cue.values() for r in g]
    pair = [r for r in rows if r['id'] in pixels]
    if len(pair) != 2 or any(_side(r) != pixels[r['id']] for r in pair):
        return
    b,a = sorted(pair, key=lambda r:pixels[r['id']])
    if (not pixels[a['id']] or pixels[b['id']] != 0 or not b.get('face')
            or b.get('_face_vector') is None or a['scan'] != b['scan']
            or a['cue'] == b['cue'] or a['seconds'] == b['seconds']
            or any(not scene.unclaimed(r) or len(scene.by_cue[r['cue']]) != 2 for r in pair)
            or len(independent(pair,cfg)) != 2):
        return
    da,db = (scene.decisions[r['id']] for r in (a,b))
    owner = db.get('person')
    if (da.get('person') or da.get('status') != 'withheld'
            or da.get('reason') != 'body_anchor_keypoint_rules'
            or da.get('attachment_blocker') != 'no_eligible_core'
            or not owner or owner in scene.protected or db.get('status') != 'provisional'
            or db.get('reason') != 'body_scene_core' or db.get('role') != 'anchor'
            or db.get('independent_support') != 1 or db.get('global_merge')
            or any((r['cue'], owner) in scene.reserved for r in pair)
            or any(r is not b and scene.decisions[r['id']].get('person') == owner for r in rows)):
        return
    # Compare both sides on raw body measurements. A previous assignment of the
    # other participant is neither necessary nor sufficient for this check.
    u,v = (next(o for o in scene.by_cue[r['cue']] if o is not r) for r in (a,b))
    rivals = [scene.decisions[r['id']] for r in (u,v)]
    digests = [quality(r).get('pixel_digest') for r in (a,b,u,v)]
    if (not all(isinstance(d,str) and d for d in digests) or len(set(digests)) != 4
            or not all(scene.eligible(r) for r in (u,v))
            or len(independent([u,v], cfg)) != 2
            or len({d.get('person') for d in rivals if d.get('person')}) > 1
            or not all(scene.guard.allows(r,[t]) for r,t in ((a,b),(b,a),(u,v),(v,u)))):
        return
    direct = scene.score(a,b)
    other = scene.score(u,v)
    gap = min(direct,other) - max(scene.score(a,v),scene.score(b,u))
    if (not direct >= scene.floor or not other >= max(.5, scene.floor + scene.margin)
            or not gap >= max(.15, 2*scene.margin)):
        return
    if any(scene.score(r,t) >= direct-scene.margin for t in rows
           if t['cue'] not in (a['cue'],b['cue']) for r in pair):
        return
    proof = dict(score=direct, margin=gap, counterpart_score=other,
                 visible_shoulder=pixels[a['id']], witness_ids=[a['id'],b['id']])
    for d in (da,db):
        accept(d,owner,'mask_pair_evidence',mask_pair=proof)

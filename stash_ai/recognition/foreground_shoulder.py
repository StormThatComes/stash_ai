"""Recheck two provisional views with a third, cropped head and shoulder."""
from collections import Counter
import json

from .body_identity import independent, quality
from .foreground_identity import accept
from .mask_usage import uses


def collect(db, rows, room):
    from .foreground_partial_cut import check_pixels
    if room <= 0 or len(rows) > 64:
        return {}
    candidates = {}
    for r in rows:
        if not r.get('face') or r.get('face_person') or r.get('rejected'):
            continue
        q = quality(r)
        review = q.get('contact_review') or {}
        size = q.get('frame_size')
        pose = json.loads(r['geometry'])
        ref = pose.get('pose_refinement') or {}
        points = set(ref.get('support_indices', ()))
        if (not {1,2} <= points or len(points & set(range(5))) < 4
                or not size or not q.get('pixel_digest') or q.get('source_gap') is not False
                or q.get('overlap') != 0 or q.get('mask_overlap_peak') or q.get('unverified_box_peak')
                or q.get('query_only') or q.get('collection_failures')
                or review.get('risk') == 'corroborated' or review.get('signals')
                or review.get('unresolved_peer_overlap') or review.get('peer_head_hits')
                or review.get('peer_only_joints') or (review.get('peers') or {}).get('max_peer_core_hits')
                or not all((review.get('stages') or {}).get(k) for k in ('validated','final_mask'))
                or not uses(pose,'contact_confirmation') or not ref.get('mask_valid')
                or ref.get('mask_conflict') or ref.get('foreign_prompt_hits')
                or (ref.get('mask_score') or 0.) < .85 or not pose.get('bounds')):
            continue
        l,t,u,v = pose['bounds']
        if {5,6} <= points and points & {11,12}:
            candidates[r['id']] = 'full'
        elif (len({5,6} & points)==1 and not points & {11,12} and r.get('face_rejected')
              and (l==0 or u==size[0]) and q.get('mask_overlap_peak')==0):
            candidates[r['id']] = 'partial'
    if list(candidates.values()).count('partial') != 1 or list(candidates.values()).count('full') < 2:
        return {}
    return {r['id']:candidates[r['id']] for r in rows if r['id'] in candidates
            and check_pixels(db,r,room,shoulder=True) is not None}


def confirm(scene, pixels):
    if not pixels or Counter(pixels.values())['partial'] != 1:
        return
    cfg = scene.settings
    if (not cfg.get('scene_match_bonus') or max(cfg['min_support'], cfg['contact_birth_support']) > 2
            or not 3 <= len(scene.by_cue) <= scene.window or any(len(g)>16 for g in scene.by_cue.values())):
        return
    partial = [r for g in scene.by_cue.values() for r in g if pixels.get(r['id'])=='partial']
    if len(partial) != 1:
        return
    q, = partial
    d = scene.decisions[q['id']]
    if (not scene.unclaimed(q) or not q.get('face_rejected') or q.get('_face_vector') is not None
            or d.get('person') or d['status']!='withheld' or d.get('reason')!='body_anchor_keypoint_rules'
            or d.get('attachment_blocker')!='no_eligible_core'):
        return
    proposals = []
    for owner, group in scene.groups.items():
        if len(group)!=2 or owner in scene.protected:
            continue
        a,b = group
        triple = [q,a,b]
        if (len({r['scan'] for r in triple})!=1 or len({r['cue'] for r in triple})!=3
                or any((r['cue'],owner) in scene.reserved for r in triple)
                or len(independent(triple,cfg))!=3):
            continue
        ordered = sorted(triple,key=lambda r:r['cue'])
        if any(u['cue']+1!=v['cue'] or not 0 < v['seconds']-u['seconds'] <= 3
               for u,v in zip(ordered,ordered[1:])):
            continue
        if (sum(r.get('_face_vector') is not None for r in group)!=1
                or any(pixels.get(r['id'])!='full' or not scene.eligible(r, allow_unbound=True)
                       or scene.decisions[r['id']].get('person')!=owner
                       or scene.decisions[r['id']].get('status')!='provisional'
                       or scene.decisions[r['id']].get('reason')!='contact_birth_pending'
                       or scene.decisions[r['id']].get('reference_scope') for r in group)
                or not any(scene.mask(r)['separated'] for r in group)):
            continue
        size = quality(q).get('frame_size')
        areas = [json.loads(r['geometry'])['pose_refinement']['mask_pixels'] for r in triple]
        if not size or any(scene.mask(r)['frame']!=size for r in group) or max(areas)>1.6*min(areas):
            continue
        direct = scene.score(a,b)
        support = min(scene.score(q,r) for r in group)
        margin = max(.1,2*scene.margin)
        if direct < scene.floor or support < scene.floor+margin:
            continue
        ids = [r['id'] for r in triple]
        rival = max((scene.score(r,t) for g in scene.by_cue.values() for t in g
                     if t['id'] not in ids for r in triple),default=-1.)
        if min(direct,support)-rival >= margin:
            proposals.append((owner,triple,dict(partial_shoulder=True,witness_ids=ids,score=direct,
                                                 support_minimum=support,margin=min(direct,support)-rival)))
    if len(proposals)==1:
        owner,triple,proof = proposals[0]
        for r in triple:
            decision = scene.decisions[r['id']]
            decision.pop('foreground_query',None)
            accept(decision,owner,'mask_pair_evidence',mask_pair=proof)

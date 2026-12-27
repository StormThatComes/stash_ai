"""Recheck a split pair against a third view and a distinct returning subject."""
from itertools import product
import json

from .body_identity import independent, quality
from .foreground_clock import separate
from .foreground_identity import evidence
from .foreground_pair_evidence import proof as pair_proof


def partial(scene, r):
    d = scene.decisions[r['id']]
    q = quality(r)
    if (d.get('reason') != 'body_anchor_keypoint_rules' or d.get('status') != 'withheld' or d.get('person')
            or r.get('_face_vector') is not None or not scene.unclaimed(r)
            or q.get('source_gap') or q.get('mask_overlap_peak') != 0 or q.get('overlap') != 0):
        return False
    from .mask_usage import uses
    pose = json.loads(r['geometry'])
    ref = pose.get('pose_refinement') or {}
    points = set(ref.get('support_indices', ()))
    review = q.get('contact_review') or {}
    stages = review.get('stages') or {}
    return (uses(pose,'contact_confirmation') and ref.get('mask_valid') and not ref.get('mask_conflict')
            and ref.get('bounds') == pose.get('bounds') and ref.get('mask_pixels')
            and not ref.get('foreign_prompt_hits') and (ref.get('mask_score') or 0.) >= .9
            and len(points & set(range(5))) >= 4 and len(points & {5,6}) == 1
            and not points & {11,12} and not q.get('query_only') and not q.get('collection_failures')
            and not review.get('signals') and not review.get('peer_head_hits') and not review.get('peer_only_joints')
            and not (review.get('peers') or {}).get('max_peer_core_hits')
            and stages.get('validated') and stages.get('final_mask'))


def supported(scene):
    cfg = scene.settings
    if not 3 <= len(scene.by_cue) <= 8 or cfg['contact_max_people'] < 2:
        return
    for cue, middle in scene.by_cue.items():
        first, last = scene.by_cue.get(cue-1, ()), scene.by_cue.get(cue+1, ())
        if not (2 <= len(first) <= 16 and 2 <= len(last) <= 16 and len(middle) <= 16):
            continue
        def single(row):
            return (row['selected'] and row['person'] and len(scene.groups[row['person']]) == 1
                    and row.get('_face_vector') is None and row['status'] == 'provisional')
        for a,b in product(filter(single, middle), filter(single, last)):
            owner = a['person']
            if (a['scan'] == b['scan'] or separate(a,b) or (cue+1,owner) in scene.reserved
                    or {r['proof'].get('reason') for r in (a,b)} != {'contact_birth_pending','body_scene_core'}):
                continue
            proof = pair_proof(scene, a, b, controlled=True)
            if not proof:
                continue
            for w in first:
                if (not partial(scene,w) or w['scan'] != a['scan'] or not 0 < a['seconds'] - w['seconds'] <= 3
                        or quality(w).get('frame_size') != quality(a).get('frame_size')
                        or len(independent([w,a,b],cfg)) != 3):
                    continue
                direct = [scene.score(w,r) for r in (a,b)]
                if (min(direct) < scene.floor + max(.1,2*scene.margin) or
                        any(v - max(scene.rival(w,r), scene.rival(r,w)) < max(.15,2*scene.margin)
                            for v,r in zip(direct,(a,b)))):
                    continue
                for x,y in product(first,last):
                    if (x is w or y is b or not all(evidence(r) and r['status'] == 'accepted'
                            and r['proof'].get('reason') in ('body_scene_core','body_core_attachment')
                            for r in (x,y)) or not x['person'] or x['person'] != y['person']
                            or len(independent([x,y],cfg)) != 2):
                        continue
                    control = scene.score(x,y)
                    if (control >= scene.floor and
                            control - max(scene.rival(x,y),scene.rival(y,x)) >= 2*scene.margin):
                        yield owner, [a,b], dict(proof, control=control, adjacent_minimum=min(direct),
                            witness_ids=[r['id'] for r in (a,b,w,x,y)])


def plans(db, scene):
    from .foreground_fragments import proposal
    from .foreground_scenes import writable
    for owner, rows, proof in supported(scene):
        if not writable(db,owner,rows[0]['scan']):
            continue
        plan = proposal(db,scene,'mask_controlled_return',[(owner,rows)],proof)
        if plan:
            yield (set(proof['witness_ids']), *plan[1:])

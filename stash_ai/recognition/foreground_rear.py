"""One provisional core and a separately measured back view, within a scene."""
from collections import Counter
import json

from .body_identity import independent, quality
from .foreground_identity import accept


def _visible(scene, r, *, anchor):
    d = scene.decisions[r['id']]
    q = quality(r)
    mask = scene.mask(r)
    review = q.get('contact_review') or {}
    if (not mask or r.get('face') or not scene.eligible(r) or d.get('reference_scope')
            or not (d.get('anchor_pixel_gate') or {}).get('eligible')
            or not mask['separated'] or not mask['frame'] or mask['pixels'] <= 0
            or q.get('source_gap') is not False or not q.get('pixel_digest')
            or q.get('overlap') != 0 or q.get('mask_overlap_peak') != 0 or q.get('unverified_box_peak')
            or review.get('risk') != 'no_signal' or review.get('signals')
            or review.get('peer_only_joints') or review.get('peer_head_hits')
            or review.get('unresolved_peer_overlap') or (review.get('peers') or {}).get('max_peer_core_hits')):
        return False
    ref = json.loads(r['geometry'])['pose_refinement']
    points = set(ref.get('support_indices', ()))
    # Never infer the missing nose. Both shoulders, hip support and visible
    # ears must be independently measured on the separated silhouettes.
    return ((ref.get('mask_score') or 0.) >= .85 and {5,6} <= points and not points & {0,1,2}
            and len(points & {3,4}) >= (2 if anchor else 1)
            and mask['torso'] >= (4 if anchor else 3))


def _verify(scene, anchor, query):
    cfg = scene.settings
    if (anchor['scan'] != query['scan'] or not 0 < abs(anchor['seconds'] - query['seconds']) <= 3
            or not _visible(scene, query, anchor=False)
            or len(independent([anchor, query], cfg)) != 2):
        return
    a, b = scene.mask(anchor), scene.mask(query)
    if a['frame'] != b['frame'] or max(a['pixels'], b['pixels']) > 1.6 * min(a['pixels'], b['pixels']):
        return
    # Use the same score, size and margin policy as two provisional masks.
    # All simultaneous subjects compete, including otherwise withheld ones.
    score = scene.score(anchor, query)
    margin = max(.1, 2 * scene.margin)
    gap = score - max(scene.rival(anchor, query), scene.rival(query, anchor))
    if not (score >= scene.floor + margin and gap >= margin):
        return
    for members in scene.by_cue.values():
        for other in members:
            if other['id'] == anchor['id'] or not scene.decisions[other['id']].get('person'):
                continue
            if max(scene.score(r, other) for r in (anchor, query)) >= scene.floor:
                return
    return dict(dual=False, rear_witness=True, score=score, margin=gap,
                witness_ids=[anchor['id'], query['id']])


def confirm(scene):
    cfg = scene.settings
    if (not cfg.get('scene_match_bonus') or max(cfg['min_support'], cfg['contact_birth_support']) > 2
            or not 2 <= len(scene.by_cue) <= scene.window
            or any(len(rows) > 16 for rows in scene.by_cue.values())):
        return
    plans = []
    for owner, group in scene.groups.items():
        if len(group) != 1 or owner in scene.protected:
            continue
        r, = group
        d = scene.decisions[r['id']]
        if (d.get('status') != 'provisional' or d.get('role') != 'anchor'
                or d.get('person') != owner or d.get('reason') != 'body_scene_core'
                or len(scene.by_cue[r['cue']]) < 2 or (r['cue'], owner) in scene.reserved
                or not _visible(scene, r, anchor=True)):
            continue
        for cue in (r['cue'] - 1, r['cue'] + 1):
            peers = scene.by_cue.get(cue, ())
            if len(peers) < 2 or (cue, owner) in scene.reserved:
                continue
            for other in peers:
                p = scene.decisions[other['id']]
                if (p.get('status') == 'withheld' and not p.get('person')
                        and p.get('reason') == 'body_anchor_keypoint_rules'
                        and p.get('attachment_blocker') == 'no_eligible_core'):
                    if proof := _verify(scene, r, other):
                        plans.append((owner, proof))
    counts = Counter(k for _, proof in plans for k in proof['witness_ids'])
    for owner, proof in plans:
        if all(counts[k] == 1 for k in proof['witness_ids']):
            for k in proof['witness_ids']:
                accept(scene.decisions[k], owner, 'mask_pair_evidence', mask_pair=proof)

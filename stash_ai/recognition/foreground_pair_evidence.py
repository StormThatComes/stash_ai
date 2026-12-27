"""Two independent masked sightings without exposing a new global reference."""
import json

from .body_identity import independent, quality
from .contact_face_evidence import retained
from .foreground_identity import accept


def observed(scene, row, dual):
    q = quality(row)
    mask = scene.mask(row)
    review = q.get('contact_review') or {}
    if (not mask or not mask['frame'] or mask['head'] < 3 or mask['torso'] < 3
            or not scene.eligible(row, allow_unbound=True) or q.get('source_gap')
            or review.get('signals') or review.get('peer_only_joints') or review.get('peer_head_hits')
            or (review.get('peers') or {}).get('max_peer_core_hits')
            or (json.loads(row['geometry'])['pose_refinement'].get('mask_score') or 0.) < .85):
        return False
    # Without a pixel comparison, require disjoint boxes. Two independently
    # linked faces can additionally tolerate the small background-box allowance.
    box, peak = q.get('box_overlap'), q.get('mask_overlap_peak')
    allowance = .1 if dual else 0.
    if (box is None or q.get('overlap') is None or not 0 <= q['overlap'] <= allowance
            or (q.get('unverified_box_peak') or 0.) > allowance
            or (peak is None and not 0 <= box <= allowance) or peak not in (0., None)):
        return False
    if dual:
        link = retained(row, q)
        return bool(link.get('confirmed') and link.get('reason') == 'same_frame_head_torso')
    return not row.get('face') or bool(row.get('face_rejected'))


def proof(scene, a, b, *, controlled=False):
    cfg = scene.settings
    if (max(cfg['min_support'], cfg['contact_birth_support']) > 2 or not cfg.get('scene_match_bonus')
            or scene.window < 2 or len(independent([a, b], cfg)) != 2):
        return
    dual = all(r.get('_face_vector') is not None for r in (a, b))
    if not dual and ((not controlled and a['scan'] != b['scan']) or not 0 < b['seconds'] - a['seconds'] <= 3
                     or any(r.get('_face_vector') is not None for r in (a, b))):
        return
    reasons = ('contact_birth_pending','body_scene_core') if controlled else ('contact_birth_pending',)
    for r in (a, b):
        d = scene.decisions[r['id']]
        if (d.get('reason') not in reasons or d.get('status') != 'provisional'
                or not d.get('person') or d['person'] in scene.protected or d.get('reference_scope')
                or len(scene.by_cue[r['cue']]) > 16 or (r['cue'], d['person']) in scene.reserved
                or not observed(scene, r, dual)):
            return
    masks = [scene.mask(r) for r in (a, b)]
    areas = [m['pixels'] for m in masks]
    if (masks[0]['frame'] != masks[1]['frame'] or max(areas) > 1.6 * min(areas)
            or not any(m['separated'] for m in masks)):
        return
    score = scene.score(a, b)
    gap = score - max(scene.rival(a, b), scene.rival(b, a))
    if score < scene.floor + max(.1, 2 * scene.margin) or gap < max(.1, 2 * scene.margin):
        return
    result = dict(dual=dual, score=score, margin=gap, witness_ids=[a['id'], b['id']])
    if dual:
        if not scene.guard.allows(a, [b]) or not scene.guard.allows(b, [a]):
            return
        face = float(scene.scores.face_similarity(a['_face_vector'], b['_face_vector']))
        if face < scene.guard.floor + .1:
            return
        result.update(face_score=face)
    return result


def confirm(scene):
    for owner, rows in scene.groups.items():
        if len(rows) != 2 or any(scene.decisions[r['id']].get('person') != owner for r in rows):
            continue
        a, b = sorted(rows, key=lambda r: r['cue'])
        if b['cue'] != a['cue'] + 1:
            continue
        if result := proof(scene, a, b):
            for r in (a, b):
                accept(scene.decisions[r['id']], owner, 'mask_pair_evidence', mask_pair=result)

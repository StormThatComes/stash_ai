"""Body-only corroboration when incomplete heads cannot supply identity votes."""
from itertools import combinations
import json
import math

from .body_identity import quality
from .contact_face_evidence import retained
from .foreground_identity import evidence
from .foreground_occupancy import _measured_crop


def candidate(row):
    """Only unclaimed, measured upper bodies with an isolated head region."""
    if not row.get('face') or row.get('face_person') or not row.get('linked_geometry') or not evidence(row):
        return False
    q = quality(row)
    review = q['contact_review']
    if (q.get('source_gap') is not False or not q.get('pixel_digest') or not q.get('frame_size')
            or review.get('signals') or review.get('peer_head_hits') or review.get('peer_only_joints')
            or review.get('unresolved_peer_overlap') or (review.get('peers') or {}).get('max_peer_core_hits')
            or (q.get('mask_overlap_peak') or 0.) > .01):
        return False
    pose = json.loads(row['geometry'])
    ref = pose['pose_refinement']
    if not _measured_crop(pose, ref) or not {5, 6}.issubset(ref.get('support_indices', ())):
        return False
    link = retained(row, q)
    if row.get('_face_vector') is None:
        return not q.get('contact_face_evidence') and row.get('face_rejected') == 'face_visibility_unmeasurable'
    upper = link.get('upper_body') or {}
    checks = upper.get('checks') or {}
    for peer in upper.get('peers') or ():
        if peer.get('competing_head'):
            return False
        if peer.get('reason') == 'separated_peer_box' and peer.get('local_box_separated'):
            continue
        if (peer.get('reason') != 'peer_mask_clear' or not peer.get('mask_available')
                or peer.get('face_fraction') != 0 or peer.get('pose_fraction') != 0):
            return False
    return (not row.get('face_rejected') and link.get('reason') == 'mask_upper_body_gap'
            and not link.get('peers')
            and not link.get('competing_face') and not upper.get('competing_face')
            and set(link.get('head_points', ())) == {0, 1, 2}
            and link.get('head_error', 1.) <= .1
            and all(checks.get(k) == 'confirmed' for k in ('head', 'shoulders', 'faces')))


def coverage(row, box, bits, x, y):
    """Check the actual shoulder pixels. A head can exclude, never identify."""
    pts = json.loads(row['geometry']).get('keypoints') or []
    if len(pts) < 7 or any(not isinstance(p, list) or len(p) != 2 or any(
            type(k) not in (int, float) or not math.isfinite(k) for k in p) for p in pts[5:7]):
        return 0
    left, top, width, height = box[:4]
    a, b = sorted(pts[5:7])
    if not (a[0] < left + width/2 < b[0] and top + height/2 < min(a[1], b[1])):
        return 0
    h, w = bits.shape
    return sum(int(bits[j, i]) for u, v in (a, b)
               if 0 <= (i := round(u)-x) < w and 0 <= (j := round(v)-y) < h)


def verify(db, scene, group, room):
    from .foreground_repetition import _pixels
    if (sum(r.get('_face_vector') is not None for r in group) != 1
            or not all(candidate(r) and scene.unclaimed(r) for r in group)
            or len({r['face'] for r in group}) != len(group)):
        return
    scores, margins = [], []
    for a, b in combinations(group, 2):
        score = scene.score(a, b)
        gap = score - max(scene.rival(a, b), scene.rival(b, a))
        if (score < max(.5, scene.floor + 2 * scene.margin) or gap < max(.2, 2 * scene.margin)
                or not scene.guard.allows(a, [b]) or not scene.guard.allows(b, [a])):
            return
        scores.append(score)
        margins.append(gap)
    mean = sum(scores) / len(scores)
    if max(scores) < .7 or mean < max(.55, scene.floor + .2):
        return
    measured = _pixels(db, group, room, shoulders=True)
    if measured and measured['mask_iou'] >= .7:
        return dict(measured, witness_ids=[r['id'] for r in group], minimum=min(scores),
                    mean=mean, margin=min(margins), face_witness_ids=[])

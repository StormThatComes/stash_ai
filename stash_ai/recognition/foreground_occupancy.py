"""Measure unsupported face occupancy without retaining decoded masks in plans."""
import json
import zlib

from .mask_usage import uses
from .retained_body_masks import mask_pixels


def _measured_crop(pose, ref):
    bounds = ref.get('bounds')
    if (not isinstance(bounds, list) or len(bounds) != 4 or bounds != pose.get('bounds')
            or any(type(n) is not int for n in bounds)):
        return False
    x, y, r, b = bounds
    count = ref.get('mask_pixels')
    return x < r and y < b and type(count) is int and 0 < count <= (r-x) * (b-y)


def unsupported_heads(db, rows, regions, room):
    """Check only lone, partial silhouettes with an unexplained face detection."""
    if not regions or room <= 0:
        return {}
    from .body_identity import quality
    found = {}
    for row in rows:
        boxes = regions.get(row['cue'])
        if not boxes or row.get('face') or row.get('face_person') or len(boxes) > 16:
            continue
        if quality(row).get('detected_people') != 1:
            continue
        pose = json.loads(row['geometry'])
        ref = pose.get('pose_refinement') or {}
        indices = set(ref.get('support_indices', ()))
        if (not uses(pose, 'contact_confirmation') or not ref.get('mask_valid')
                or not _measured_crop(pose, ref)
                or not {5, 6} <= indices or indices & {0, 1, 2, 11, 12}):
            continue
        x, y, right, bottom = pose['bounds']
        width, height = right - x, bottom - y
        size = width * height
        if size <= 0 or size * 2 > room:
            continue
        decoded = _read_mask(db, (row, ref, None))
        if decoded is None:
            continue
        _, bits = decoded
        del decoded
        try:
            for l, t, r, b in boxes:
                x1, y1, x2, y2 = round(l) - x, round(t) - y, round(r) - x, round(b) - y
                if min(x2 - x1, y2 - y1) < 16 or x2 <= 0 or y2 <= 0:
                    continue
                count = int(bits[max(y1, 0):y2, max(x1, 0):x2].sum())
                fraction = count / ((x2 - x1) * (y2 - y1))
                if fraction >= .8:
                    found[row['id']] = max(found.get(row['id'], 0.), fraction)
        finally:
            del bits
    return found


def _supported_elsewhere_in_scan(scene, oid, decision):
    """The suspect attachment is expendable only with two surviving local anchors."""
    owner = decision.get('person')
    if not owner or (decision.get('reason'), decision.get('status')) != ('body_core_attachment', 'accepted'):
        return False
    group = scene.groups.get(owner, ())
    current = next((r for r in group if r['id'] == oid), None)
    if not current:
        return False
    witnesses = set(decision.get('witness_ids') or ())
    cues = set()
    for r in group:
        d = scene.decisions[r['id']]
        if (r['id'] in witnesses and r['scan'] == current['scan'] and r['cue'] != current['cue']
                and d.get('person') == owner and d.get('status') == 'accepted'
                and d.get('reason') == 'body_scene_core' and d.get('role') == 'anchor'):
            cues.add(r['cue'])
            if len(cues) >= 2:
                return True
    return False


def withhold(scene, occupied):
    """Withdraw only the suspect auxiliary, preserving anchors and face claims."""
    from .foreground_identity import change
    for oid, fraction in occupied.items():
        d = scene.decisions.get(oid, {})
        if (d.get('role') == 'auxiliary'
                and (d.get('person') not in scene.protected or _supported_elsewhere_in_scan(scene, oid, d))
                and (d.get('reason'), d.get('status')) in (('body_core_attachment', 'accepted'),
                                                           ('anonymous_body_track', 'provisional'))):
            change(d, None, 'mask_unexplained_head', status='withheld',
                   unexplained_face_fraction=fraction)


def _read_mask(db, item):
    row, ref, _ = item
    x, y, r, b = ref['bounds']
    # Bound the compressed input before materializing a blob in Python. The
    # stored format is a zlib stream over one bit per crop pixel.
    size = ((r - x) * (b - y) + 7) // 8
    packed = db.execute("SELECT mask FROM body_quality_masks WHERE observation=? "
                        "AND typeof(mask)='blob' AND length(mask)<=?", (row['id'], size * 2 + 64)).fetchone()
    if not packed or not packed[0]:
        return
    try:
        bits = mask_pixels(packed[0], r - x, b - y)
    except (ValueError, zlib.error):
        return
    if int(bits.sum()) == ref['mask_pixels']:
        return (x, y, r, b), bits


def _intersection(left, right):
    import numpy as np
    (x, y, r, b), a = left
    (u, v, s, t), c = right
    l, top, end, bottom = max(x, u), max(y, v), min(r, s), min(b, t)
    if l >= end or top >= bottom:
        return 0
    return int(np.count_nonzero(a[top-y:bottom-y, l-x:end-x] & c[top-v:bottom-v, l-u:end-u]))


def _split_proof(db, target, peers, room):
    """Fixed upper bound of three decoded masks and one intersection at once."""
    items = (target, *peers)
    sizes = [(r-x)*(b-y) for _, ref, _ in items for x, y, r, b in [ref['bounds']]]
    if min(sizes) <= 0 or sum(sizes) + max(sizes) > room:
        return
    counts = [ref['mask_pixels'] for _, ref, _ in items]
    if min(counts[1:]) < .25 * counts[0]:
        return
    a, b, c = [_read_mask(db, item) for item in items]
    if a is None or b is None or c is None or _intersection(b, c):
        return
    overlaps = [_intersection(a, m) for m in (b, c)]
    if (min(overlaps) >= .25 * counts[0] and sum(overlaps) >= .67 * counts[0]
            and all(n >= .45 * area for n, area in zip(overlaps, counts[1:]))):
        return dict(witness_ids=[r['id'] for r, _, _ in peers],
                    mask_fraction=[n / counts[0] for n in overlaps])


def split_masks(db, rows, room):
    """A nearby pair of disjoint silhouettes can veto, never create, a member."""
    from collections import defaultdict
    from .body_identity import quality

    candidates = []
    separated = defaultdict(list)
    for row in rows:
        q = quality(row)
        shape = q.get('frame_size')
        if not shape or q.get('source_gap') or q.get('mask_overlap_peak') != 0:
            continue
        pose = json.loads(row['geometry'])
        ref = pose.get('pose_refinement') or {}
        indices = set(ref.get('support_indices', ()))
        if (not uses(pose, 'contact_confirmation') or not ref.get('mask_valid') or ref.get('mask_conflict')
                or not _measured_crop(pose, ref) or (ref.get('mask_score') or 0.) < .75
                or ref.get('foreign_prompt_hits') or not indices & {5, 6} or not indices & {11, 12}
                or q.get('collection_failures') or q.get('query_only') or row.get('rejected')):
            continue
        frame = shape[0] * shape[1]
        item = row, ref, shape
        if ref.get('separated') and ref['mask_pixels'] >= .05 * frame:
            separated[row['cue']].append(item)
        if (not row.get('face_person') and (not row.get('face') or row.get('face_rejected'))
                and ref['mask_pixels'] >= .15 * frame and (q.get('box_overlap') or 0.) < .15):
            candidates.append(item)
    found = {}
    for item in candidates:
        row, _, shape = item
        for offset in (-1, 1):
            peers = separated.get(row['cue'] + offset, ())
            if len(peers) != 2 or any(s != shape or not 0 < abs(r['seconds'] - row['seconds']) <= .75
                                      for r, _, s in peers):
                continue
            proof = _split_proof(db, item, peers, room)
            if proof:
                found[row['id']] = proof
                break
    return found


def veto_splits(scene, split):
    from .foreground_identity import change
    for oid, proof in split.items():
        d = scene.decisions.get(oid, {})
        if (d.get('status') == 'provisional' and d.get('person') not in scene.protected
                and d.get('reason') in ('body_scene_core', 'contact_birth_pending')):
            change(d, None, 'mask_multiple_foregrounds', status='withheld', mask_split=proof)

"""Find an anchored mesh owner and independent SAM seeds in contested RF foreground."""
import numpy as np

from .mask_cleanup import inside
from .rf_contact_mesh import evidence, _plane
from .rf_instances import roi_for
from .rf_mesh_masks import for_people

EXTRA = {'extra_limb_regions', 'wide_limb', 'extra_leg_bands', 'extra_foot_regions', 'multiple_face_regions', 'extra_head'}


def _peer(check, i, mask, own, distance, *, reserve=2):
    """Prefer a unique measured neighbour. A second RF query is not necessary."""
    from .rf_contact_rtmo import anchors, views
    peers = []
    for j in range(len(check.bounds)):
        if j == i:
            continue
        indices, _ = check._support(j, mask, avoid=own, distance=distance)
        if len(indices):
            peers.append((check.bounds[j], (check.xy[j], check.valid[j]), 'pose', j))
    if len(peers) == 1:
        return peers[0]
    if peers or not check.settings.get('rf_contact_rtmo'):
        return None
    options = []
    for angle, xy, conf, scores in views(check.state, reserve=reserve):
        hit = anchors(mask, xy, conf, scores, own, distance)
        if hit is None:
            continue
        score, points = hit
        j = np.linalg.norm(xy - points[0], axis=-1).min(axis=1).argmin()
        valid = (conf[j] >= .45) & (xy[j] >= 0).all(axis=1) & (xy[j] < check.state.size).all(axis=1)
        if valid.sum() < 4:
            continue
        pts = xy[j, valid]
        box = roi_for([[*pts.min(axis=0), *(pts.max(axis=0)+1)]], check.state.size, .18)
        if min(box[2]-box[0], box[3]-box[1]) >= 12:
            options.append((score, box, (xy[j], valid), f'rtmo_{angle}', None))
    if options:
        return max(options, key=lambda item: item[0])[1:]


def _deep(region, avoid, distance):
    """One well separated interior seed per substantial connected patch."""
    import cv2
    bits = region.astype(np.uint8)
    for point in avoid:
        cv2.circle(bits, tuple(np.floor(point).astype(int)), round(distance), 0, -1)
    depth = cv2.distanceTransform(np.pad(bits, 1), cv2.DIST_L2, 3)[1:-1, 1:-1]
    _, labels, stats, _ = cv2.connectedComponentsWithStats(bits)
    points = []
    for j in np.argsort(-stats[1:, 4])[:3] + 1:
        x, y, w, h, count = stats[j]
        if count < max(24, distance**2):
            break
        roi = np.s_[y:y+h, x:x+w]
        values = depth[roi] * (labels[roi] == j)
        dy, dx = np.unravel_index(values.argmax(), values.shape)
        if values[dy, dx] >= max(2, .35*distance):
            points.append((x+dx, y+dy))
    return np.asarray(points, np.float32).reshape(-1, 2)


def propose(check, i, mask, distance, record, *, alternatives=0, extra=None, surfaces=None):
    from .rf_contact_priority import sensitive
    from .rf_mesh_audit import skipped
    state = check.state
    trace = state.trace[state.indices[i]]
    signals = set(trace.get('contact_signals', ()))
    if not signals:
        skipped(state, check.bounds[i], 'no contact signals')
        return None
    xy, valid = check.xy[i], check.valid[i]
    own = xy[valid]
    # A speculative fit must not crowd out three rotated/cropped views, the
    # pair's two pose checks or the ordinary two-way Negative Mask decode.
    s = state.settings
    pair_retry = (len(check.bounds) == 1 and s.get('rf_recover_pair') and s.get('rf_seg_rotation_retry'))
    local_retry = (s.get('rf_contact_recovery') and s.get('rf_contact_roi_retry')
                   and not signals.intersection(EXTRA))
    reserve = 1
    if pair_retry or local_retry:
        reserve += 7 + alternatives
    # Avoid spending the last viable fit on speculative RTMO views.
    floor = reserve + 2 + int(bool(s.get('rf_contact_mesh_fov') and not s.get('rf_contact_mesh_anny')))
    peer = _peer(check, i, mask, own, distance, reserve=floor if sensitive(s) else 2)
    boxes, poses = [check.bounds[i]], [(xy, valid)]
    if peer:
        boxes.append(peer[0])
        poses.append(peer[1])
    expanded = (trace.get('contact_priority') in ('observe', 'local')
                or (not peer and not signals.intersection(EXTRA)))
    if expanded and not sensitive(s):
        skipped(state, boxes[0], 'no independent peer or extra body evidence')
        return None
    report = record['rf_mesh_generation'] = dict(peer=peer[2] if peer else 'single', boxes=boxes,
                                               reserved_jobs=reserve)
    if expanded:
        report['expanded'] = True
    masks = for_people(state, i, mask, [i, peer[3]] if peer else [i])
    scores = getattr(check, 'confidence', None)
    confidence = None
    if scores is not None:
        confidence = [scores[i]]
        if peer:
            confidence.append(scores[peer[3]] if peer[3] is not None else None)
    fit = evidence(state, boxes, report, poses=poses, reserve=reserve, masks=masks,
                   confidence=confidence, suspect=bool(signals.intersection(EXTRA)))
    if fit is None:
        return None
    if expanded:
        from .rf_mesh_anatomy import measure
        summary = measure(mask, fit[0], (xy, valid & inside(mask, xy)), fit[1] if peer else None)
        report['anatomy'] = summary
        if (summary['status'] != 'excess_foreground' or summary['gaps']
                or (not peer and len(check.bounds) > 1)):
            report['mesh'] = 'anatomy_only'
            return None
        if surfaces is not None:
            surfaces[()] = fit
    source = getattr(state, 'contact_source', state)
    variants = getattr(source, 'mesh_alternatives', ()) if extra is not None else ()
    if len(variants) < 2:
        return _seeds(fit, poses, mask, state, distance, report)

    reverse = fit[0] is not variants[0][1][0]
    tried, first = set(), None
    reports = report['variants'] = []
    for names, planes in variants:
        if reverse:
            names, planes = names[::-1], planes[::-1]
        attempt = dict(sources=list(names))
        reports.append(attempt)
        proposal = _seeds(planes, poses, mask, state, distance, attempt)
        if proposal is None:
            continue
        positive, negative, _ = proposal
        key = tuple(tuple(sorted(map(tuple, np.rint(points)))) for points in (positive, negative))
        if key in tried:
            attempt['mesh'] = 'duplicate_prompts'
            continue
        tried.add(key)
        if expanded and surfaces is not None:
            surfaces[tuple(names)] = planes
        if first is None:
            first = proposal
            report.update(prompt_count=len(negative), variant=list(names))
        else:
            extra.append((*proposal, list(names)))
    return first


def _seeds(fit, poses, mask, state, distance, report):
    import cv2
    from .rf_contact_candidates import target_points
    xy, valid = poses[0]
    own = xy[valid]
    for plane, (points, measured) in zip(fit, poses):
        scaled = points[measured] * np.asarray(plane.shape[::-1]) / state.size
        if inside(plane, scaled).sum() < max(3, .45 * len(scaled)):
            report['mesh'] = 'unanchored'
            return None
    projected = _plane(fit[0], mask)
    if (mask & projected).sum() < .5 * projected.sum():
        report['mesh'] = 'unrelated'
        return None
    if len(fit) == 2:
        unexplained = mask & _plane(fit[1], mask)
    else:
        # A single fit also needs a thick region outside the padded owner.
        # The sensitive path additionally checks anatomy before and after SAM.
        radius = max(2, round(distance))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*radius+1,)*2)
        unexplained = mask & ~cv2.dilate(projected.astype(np.uint8), kernel).astype(bool)
    rival = _deep(unexplained, own, distance)
    supported = valid & inside(mask & projected, xy)
    positive = target_points(xy, supported, state.settings['max_prompt_points'])
    if len(positive) < max(2, state.settings['min_prompt_points']) or not len(rival):
        report['mesh'] = 'no_prompts'
        return None
    report['prompt_count'] = len(rival)
    return positive, rival, projected

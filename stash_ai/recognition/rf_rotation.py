"""Evaluate alternate camera rolls in original image coordinates."""

from contextlib import ExitStack, closing
import math

import numpy as np
from PIL import Image

from . import detection_phases as phases
from . import limb_selection
from .mask_cleanup import inside
from .profiling import pipeline_count, pipeline_stage, pipeline_timing
from .refinement_budget import budget
from .rf_instances import assignment
from .temporal_prompts import TORSO, borrow

CHAINS = ((5, 7), (7, 9), (6, 8), (8, 10), (11, 13), (13, 15), (12, 14), (14, 16))
LIMBS = [k for _, k in CHAINS]


def references(bounds, matches, xy, margin):
    """Match independent full-image skeletons once. No two people can claim one reference."""
    costs = np.zeros((len(bounds), len(xy)))
    for i, (l, t, r, b) in enumerate(bounds):
        for j, points in enumerate(xy):
            x, y = points.T
            valid = (x >= 0) & (y >= 0)
            hits = valid & (l <= x) & (x < r) & (t <= y) & (y < b)
            if i in matches:
                hits &= inside(matches[i].mask, points)
            if hits.sum() >= 3 and hits[list(TORSO)].any():
                costs[i, j] = hits.sum() / valid.sum()
    return {i: xy[j] for i, j, _ in assignment(costs, margin)}


def _mask_roll(mask):
    """The long axis of a silhouette has two possible directions."""
    if mask is not None:
        y, x = np.nonzero(mask)
        if len(x) >= 3:
            values, vectors = np.linalg.eigh(np.cov([x, y]))
            if values[1] > 1.5 * values[0]:
                u, v = vectors[:, -1]
                return round(math.degrees(math.atan2(-u, v)))
    return None


def _targeted(box, xy, supported, mask, others, trusted):
    """Choose one signed torso correction, or at most two ambiguous views."""
    if trusted:
        own = supported.copy()
        for rival in others:
            own &= ~inside(rival.mask, xy)
        # A shoulder and the opposite hip alone can suggest a false tilt.
        sides = [xy[hip] - xy[shoulder] for shoulder, hip in ((5, 11), (6, 12))
                 if own[shoulder] and own[hip]]
        # Reject collapsed pairs and opposite directions before averaging.
        if sides and np.dot(sides[0], sides[-1]) > 0:
            dx, dy = np.mean(sides, axis=0)
            pipeline_count('rf_rotation_targeted_torso')
            roll = round(math.degrees(math.atan2(-dx, dy)))
            # Compare at the same whole-degree precision used for the warp.
            if abs(roll) < 45:
                pipeline_count('rf_rotation_targeted_upright')
                return []
            return [roll % 360]

    roll = _mask_roll(mask)
    if roll is not None:
        pipeline_count('rf_rotation_targeted_mask')
        # Canonical ordering makes the retry budget independent of eigenvector sign.
        axis = roll % 180
        return [a for a in (axis, axis + 180) if 45 <= a <= 315]
    pipeline_count('rf_rotation_targeted_box')
    return [90, 270] if box[2] - box[0] >= box[3] - box[1] else [180]


def angles(mode, xy, supported, mask):
    if mode == 'off':
        return []
    result = []
    if mode in ('adaptive', 'all'):
        shoulders, hips = ([k for k in pair if supported[k]] for pair in (TORSO[:2], TORSO[2:]))
        if shoulders and hips:
            vector = xy[hips].mean(axis=0) - xy[shoulders].mean(axis=0)
            result.append(round(math.degrees(math.atan2(-vector[0], vector[1]))))
        elif (roll := _mask_roll(mask)) is not None:
            result.extend([roll, roll + 180])
    result.extend((90, 270, 180))
    if mode == 'all':
        result.extend((45, -45))
    return list(dict.fromkeys(a % 360 for a in result if a % 360))


def transform(w, h, angle):
    import cv2

    matrix = cv2.getRotationMatrix2D(((w - 1) / 2, (h - 1) / 2), angle, 1)
    dims = np.ceil(np.abs(matrix[:, :2]) @ [w, h] - 1e-8).astype(int)
    matrix[:, 2] += (dims - [w, h]) / 2
    return matrix, tuple(map(int, dims))


def _restore(prediction, box, matrix):
    import cv2

    xy, scores, meta = prediction
    l, t, r, b = box
    inverse = cv2.invertAffineTransform(matrix)
    coords = xy @ inverse[:, :2].T + inverse[:, 2] + [l, t]
    x, y = coords[0].T
    valid = (
        (scores > 0) & (xy >= 0).all(axis=2) & (l - 0.5 <= x) & (x < r - 0.5) & (t - 0.5 <= y) & (y < b - 0.5)
    )
    coords = np.clip(coords, [l, t], [r - 1, b - 1])
    # Secondary peaks are in the rotated heatmap's coordinates and cannot be reused.
    return (
        np.where(valid[..., None], coords, -1).astype(xy.dtype),
        np.where(valid, scores, 0),
        {k: np.where(valid, v, 0) if not k.startswith('alt_') else np.zeros_like(v) for k, v in meta.items()},
    )


@pipeline_stage('rf_rotated_pose')
def _batch(pose, jobs):
    import cv2

    with ExitStack() as stack:
        frames = []
        for image, box, matrix, size in jobs:
            with image.crop(box) as crop:
                rgb = cv2.warpAffine(np.asarray(crop), matrix, size, borderValue=(255, 255, 255))
            view = stack.enter_context(closing(Image.fromarray(rgb)))
            frames.append((view, [(0, 0, *size)]))
        with pipeline_timing('rf_rotation_predict'):
            predictions = pose.predict_many(frames)
        pipeline_count('rf_rotation_batches')
        return [_restore(row, box, matrix)
                for row, (_, box, matrix, _) in zip(predictions, jobs, strict=True)]


def rotated_many(pose, requests, queue_bytes):
    """Keep only one estimator batch of expanded RGB crops live at a time."""
    jobs, results, total = [], [], 0
    for image, box, angle in requests:
        l, t, r, b = box
        matrix, size = transform(r - l, b - t, angle)
        charge = 4 * size[0] * size[1]  # Pillow's RGB storage
        if jobs and (len(jobs) >= pose.batch_size or total + charge > queue_bytes):
            results.extend(_batch(pose, jobs))
            jobs, total = [], 0
        jobs.append((image, box, matrix, size))
        total += charge
    if jobs:
        results.extend(_batch(pose, jobs))
    return results


def rotated(pose, image, box, angle):
    return rotated_many(pose, [(image, box, angle)], 0)[0]


def temporal_support(previous, current, i, points, valid):
    if not current:
        return []
    core = [k for k in TORSO if k in current[1][i][1]]
    if len(core) < 2:
        return []
    supported = []
    for k in LIMBS:
        if valid[k]:
            for neighbour in previous:
                trace = {}
                borrow(neighbour, current, i, core, 1, trace, local={k: points[k]})
                if any(index == k for index, _ in trace.get('temporal_prompts', ())):
                    supported.append(k)
                    break
    return supported


def resolve_limbs(raw, temporal, i, mask, others, settings, trace):
    """Only choose a current heatmap peak corroborated by a unique adjacent torso."""
    from .limb_ownership import alternate

    if mask is None or temporal[1] is None or 'alt_strength' not in raw[2]:
        return raw
    points, scores, meta = raw
    xy = points[0].copy()
    possible = np.zeros(17, bool)
    for k in LIMBS:
        if scores[0, k] <= 0 or inside(mask, [xy[k]])[0]:
            continue
        peak = alternate(raw, 0, k, mask.shape[::-1])
        if (
            peak is not None
            and scores[0, k] * meta['alt_strength'][0, k] > settings['min_keypoint_score']
            and inside(mask, [peak])[0]
            and not any(inside(p.mask, [peak])[0] for p in others)
        ):
            possible[k], xy[k] = True, peak
    selected = temporal_support(*temporal, i, xy, possible)
    if not selected:
        return raw
    points, scores, meta = points.copy(), scores.copy(), {k: v.copy() for k, v in meta.items()}
    points[0, selected] = xy[selected]
    scores[0, selected] *= meta['alt_strength'][0, selected]
    meta['alt_strength'][0, selected] = 0
    trace['adjacent_peak_indices'] = selected
    return points, scores, meta


def quality(candidate, box, mask, rivals, ref, settings, temporal, i):
    points, scores, prob = candidate
    xy, score = points[0], scores[0]
    l, t, r, b = box
    diagonal = np.hypot(r - l, b - t)
    x, y = xy.T
    valid = (
        (score > settings['min_keypoint_score'])
        & (prob['presence'][0] > settings['min_presence'])
        & (prob['visibility'][0] > settings['min_visibility'])
        & (l <= x)
        & (x < r)
        & (t <= y)
        & (y < b)
    )
    if 'flip_agreement' in prob:
        valid &= prob['flip_agreement'][0] >= 0.5
    support = valid & inside(mask, xy) if mask is not None else valid
    foreign = np.zeros(len(x), bool)
    for rival in rivals:
        foreign |= valid & inside(rival.mask, xy)
    conflict = int(foreign.sum())
    agreement = disagreement = 0
    if ref is not None:
        measured = valid & (ref >= 0).all(axis=1)
        close = np.linalg.norm(ref - xy, axis=1) < limb_selection.REFERENCE_FRACTION * diagonal
        agreement, disagreement = int((measured & close).sum()), int((measured & ~close).sum())
    temporal_hits = temporal_support(*temporal, i, xy, support & ~foreign)
    core = int(support[list(TORSO)].sum())
    anatomy = sum(
        1 if 0.015 < np.linalg.norm(xy[a] - xy[b]) / diagonal < 0.65 else -2
        for a, b in CHAINS
        if support[a] and support[b]
    )
    spread = len(set(map(tuple, np.round(xy[support] / max(2, diagonal * 0.025)))))
    value = (
        score[support].sum()
        + 0.5 * core
        + 0.3 * anatomy
        - 2 * conflict
        - (int(support.sum()) - spread)
        + 0.5 * (agreement - disagreement)
        + len(temporal_hits)
    )
    return dict(
        quality=round(float(value), 4),
        supported=int(support.sum()),
        head=int(support[:3].sum()),
        core=core,
        foreign=conflict,
        verified=agreement,
        disputed=disagreement,
        adjacent_limbs=temporal_hits,
    ), support


def _reserve(state, settings, box, i, target, baseline):
    """Leave a weak unmatched primary its rotations before reserving mask jobs."""
    if state is None or hasattr(state, 'retry_budget') or not settings.get('rf_contact_recovery'):
        return 0
    reserve = settings.get('rf_contact_reserve_jobs', 0)
    if not reserve or target is not None or baseline['supported'] >= settings['rf_min_joints']:
        return reserve
    # Without a matched instance or a usable primary pose we cannot yet
    # distinguish a rival's points. Only defer a secondary overlapping box
    # if an earlier well-supported subject already anchors this local search.
    from .rf_instances import iou
    for j in range(i):
        prior = state.trace[j].get('variants')
        if (prior and prior[0]['core'] >= 2 and prior[0]['supported'] >= settings['rf_min_joints']
                and iou(box, state.bounds[j]) >= max(.01, settings['overlap_threshold'])):
            return reserve
    return 0


def plan(image, box, i, raw, target, others, reference, settings, temporal, trace):
    """Charge retries in detector order, before batching any model work."""
    mask = target.mask if target else None
    baseline, supported = quality(raw, box, mask, others, reference, settings, temporal, i)
    trace['variants'] = [dict(angle=0, **baseline)]
    trace['angle'] = 0
    xy = raw[0][0]
    inverted = any(supported[a] and supported[b] and xy[a, 1] > xy[b, 1] for a, b in ((5, 11), (6, 12)))
    mode = settings['rf_rotation']
    if mode == 'off':
        return []
    reasons = dict(
        low_support=baseline['supported'] < settings['rf_min_joints'],
        foreign=baseline['foreign'] > 0,
        inverted=inverted,
        copied=bool(trace.get('copied_core')),
        disputed=baseline['disputed'] > baseline['verified'],
        wide=box[2] - box[0] >= box[3] - box[1],
    )
    if not any(reasons.values()):
        return []
    pipeline_count('rf_rotation_candidates')
    if reasons['wide'] and sum(map(bool,reasons.values())) == 1:
        pipeline_count('rf_rotation_wide_only')
    for reason, active in reasons.items():
        if active:
            pipeline_count('rf_rotation_trigger_' + reason)
    if mode == 'targeted':
        trusted = not (reasons['copied'] or reasons['disputed'])
        proposed = _targeted(box, xy, supported, mask, others, trusted)
    else:
        proposed = angles(mode, xy, supported, mask)
    trials = []
    state = getattr(image, '_rf_state', None)
    reserve = max(_reserve(state, settings, box, i, target, baseline),
                  getattr(state, 'collision_reserve', 0))
    allowance = budget(image, settings)
    for angle in proposed:
        if reserve and allowance.remaining <= reserve:
            trace['contact_reserved_jobs'] = allowance.remaining
            break
        if not allowance.admit('rf_rotation', record=trace):
            break
        trials.append(angle)
    return trials


def choose(pose, image, view, box, i, raw, target, others, reference, settings, temporal, trace, *, trials=None):
    if trials is None:
        angles = plan(image, box, i, raw, target, others, reference, settings, temporal, trace)
        trials = ((angle, rotated(pose, view, box, angle)) for angle in angles)
    mask = target.mask if target else None
    baseline = trace['variants'][0]
    best, result = baseline, raw
    views = {0: limb_selection.View(raw, adjacent=tuple(baseline['adjacent_limbs']))}
    for angle, candidate in trials:
        pipeline_count(f'rf_rotation_tested_{int(angle)%360}')
        stats, _ = quality(candidate, box, mask, others, reference, settings, temporal, i)
        trace['variants'].append(dict(angle=angle, **stats))
        phases.pose(
            image, f'RF pose · D{i} · {angle}° · score {stats["quality"]}', [box], candidate, indices=[i]
        )
        # A single point or a cluster entirely on a rival cannot establish orientation.
        independent = stats['supported'] - (stats['foreign'] if mask is None else 0)
        if stats['core'] < baseline['core'] or stats['foreign'] > baseline['foreign'] or independent < 2:
            continue
        views[angle] = limb_selection.View(candidate, adjacent=tuple(stats['adjacent_limbs']))
        if stats['quality'] > best['quality']:
            best, result, trace['angle'] = stats, candidate, angle
    if len(trace['variants']) > 1:
        pipeline_count('rf_rotation_evaluated_people')
        if trace['angle']:
            pipeline_count('rf_rotation_selected_people')
            pipeline_count(f"rf_rotation_selected_{int(trace['angle'])%360}")
    # Keep only admitted, non-winning measurements until the final RF mask is known.
    from .pose_refinement_config import head_retry
    state = getattr(image, '_rf_state', None)
    if (len(views) > 1 and head_retry(settings) and hasattr(state, 'head_views')
            and state.trace[i] is trace):
        state.head_views[i] = [(a, v) for a, v in views.items() if a != trace['angle']]
    overrides = limb_selection.select(views, trace['angle'], box, mask, settings, rivals=others, reference=reference)
    if not overrides:
        return result
    # Keep the scored trials intact for replay, including cached first-pass data.
    points, scores, meta = result
    mixed = points.copy(), scores.copy(), {key: values.copy() for key, values in meta.items()}
    row = mixed[0][0], mixed[1][0], {key: values[0] for key, values in mixed[2].items()}
    if not trace['angle']:
        pipeline_count('rf_rotation_limbs_only_people')
    for angle, joints in overrides.values():
        pipeline_count(f'rf_rotation_limb_source_{int(angle)%360}')
        views[angle].copy_into(row, joints)
    trace['limb_angles'] = {limb: angle for limb, (angle, _) in overrides.items()}
    trace['selected'] = quality(mixed, box, mask, others, reference, settings, temporal, i)[0]
    return mixed

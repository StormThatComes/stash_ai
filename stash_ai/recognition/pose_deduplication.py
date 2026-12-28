"""Conservative greedy suppression from the first PMPose pass, before SAM."""
from collections import Counter

import numpy as np

from .profiling import pipeline_stage, pipeline_timing, count


CORE = np.array([0, 1, 2, 3, 4, 5, 6, 11, 12])
REGIONS = {'head': (0, 1, 2, 3, 4), 'shoulders': (5, 6), 'hips': (11, 12)}
MAX_COMPARISONS = 50_000
MAX_AUDIT_KEPT_PAIRS = 128


def _measurements(bounds, prediction, settings):
    points, scores, probabilities = prediction
    n = len(bounds)
    boxes = np.asarray(bounds, dtype=np.float64).reshape(n, 4)
    if (points.shape != (n, 17, 2) or scores.shape != (n, 17)
            or set(probabilities) not in ({'presence', 'visibility'}, {'presence', 'visibility', 'flip_agreement'},
                    {'presence','visibility','flip_agreement','alt_x','alt_y','alt_strength'})
            or any(v.shape != (n, 17) for v in probabilities.values())
            or not np.isfinite(boxes).all() or np.any(boxes[:, 2:] <= boxes[:, :2])
            or not np.isfinite(points).all()
            or any(not np.isfinite(v).all() or np.any((v < 0) | (v > 1))
                   for v in (scores, *probabilities.values()))):
        raise ValueError('PMPose deduplication requires finite, valid boxes and COCO17 predictions.')
    valid = ((points[:, :, 0] >= boxes[:, None, 0]) & (points[:, :, 0] < boxes[:, None, 2]) &
             (points[:, :, 1] >= boxes[:, None, 1]) & (points[:, :, 1] < boxes[:, None, 3]) &
             (scores > settings['min_keypoint_score']) &
             (probabilities['presence'] > settings['min_presence']) &
             (probabilities['visibility'] > settings['min_visibility']))
    valid[:, [7, 8, 9, 10, 13, 14, 15, 16]] = False
    # A fixed denominator rewards reliable coverage, not just a few high scores.
    quality = (scores * probabilities['presence'] * probabilities['visibility'] * valid).sum(axis=1) / len(CORE)
    return boxes, valid, quality


def _compare(a, b, boxes, points, valid, settings):
    lo, hi = np.maximum(boxes[a, :2], boxes[b, :2]), np.minimum(boxes[a, 2:], boxes[b, 2:])
    intersection = float(np.maximum(0, hi-lo).prod())
    areas = (boxes[[a, b], 2:] - boxes[[a, b], :2]).prod(axis=1)
    record = dict(detector_indices=[int(a), int(b)],
                  box_iou=intersection / float(areas.sum()-intersection),
                  box_overlap=intersection / float(areas.min()),
                  shared_indices=[], matched_indices=[], matched_regions=[])
    if not intersection:
        return 'no_box_overlap', record
    shared = np.flatnonzero(valid[a] & valid[b])
    record['shared_indices'] = shared.tolist()
    scale = float(np.linalg.norm(boxes[[a, b], 2:] - boxes[[a, b], :2], axis=1).min())
    distances = np.linalg.norm(points[a, shared] - points[b, shared], axis=1) / scale
    near = distances <= settings['max_point_distance']
    matched = shared[near]
    regions = [name for name, indices in REGIONS.items() if np.isin(matched, indices).any()]
    record.update(matched_indices=matched.tolist(), normalized_distances=distances.tolist(),
                  normalization_pixels=scale, match_fraction=float(near.mean()) if len(near) else 0.,
                  matched_regions=regions, max_normalized_distance=float(distances.max()) if len(distances) else None)
    # A separate reliable head or torso is contrary evidence, even when many
    # other points happen to coincide. Never assume upright anatomy.
    for name, indices in REGIONS.items():
        region = np.isin(shared, indices)
        if region.sum() >= 2 and np.median(distances[region]) > settings['max_point_distance']:
            return 'distinct_heads' if name == 'head' else 'distinct_torsos', record
    if np.any(distances > 2 * settings['max_point_distance']):
        return 'conflicting_core', record
    if len(shared) < settings['min_shared_points']:
        return 'insufficient_shared_core', record
    if len(matched) < settings['min_shared_points'] or near.mean() < settings['min_match_fraction']:
        return 'insufficient_core_agreement', record
    if len(regions) < 2:
        return 'single_region_support', record
    for index in (a, b):
        xy = points[index, matched]
        span = float(np.linalg.norm(xy[:, None] - xy[None], axis=2).max()) / scale
        if span < max(.1, 2 * settings['max_point_distance']):
            return 'collapsed_core_support', record
    return 'duplicate_core', record


@pipeline_stage('pmpose_pose_deduplication')
def select(bounds, prediction, settings, *, audit=False, reserves=None, confirmed=(), independent=()):
    boxes, valid, quality = _measurements(bounds, prediction, settings)
    points = prediction[0]
    order = sorted(range(len(boxes)), key=lambda i: (-quality[i], -int(valid[i].sum()), i))
    reserves = reserves or {}
    # The first-pass primary always gets evaluated before its reserve.
    order.sort(key=lambda i: i in reserves)
    kept, suppressed, comparisons, reasons = [], [None] * len(boxes), [], Counter()
    total = omitted = retained_records = 0
    for candidate in order:
        if candidate in reserves:
            primary = reserves[candidate]
            primary = primary if suppressed[primary] is None else suppressed[primary]
            if primary not in kept:
                continue
            reason, detail = _compare(primary,candidate,boxes,points,valid,settings)
            if not (primary in independent and candidate in independent) and candidate not in confirmed and reason not in ('distinct_heads','distinct_torsos'):
                suppressed[candidate] = primary
                reasons['unconfirmed_reserve'] += 1
                if audit:
                    comparisons.append(dict(detail, reason='unconfirmed_reserve', decision='suppress',
                                            representative_index=primary))
                continue
        for representative in kept:
            total += 1
            if total > MAX_COMPARISONS:
                raise ValueError('PMPose deduplication comparison budget exceeded; reduce pose.max_people_per_frame.')
            reason, comparison = _compare(representative, candidate, boxes, points, valid, settings)
            if reason == 'duplicate_core' and candidate in independent and representative in independent:
                reason = 'distinct_masks'
            reasons[reason] += 1
            duplicate = reason == 'duplicate_core'
            # Always keep suppression evidence; cap overlapping pairs kept as
            # separate people. Non-overlapping pairs have an aggregate count.
            if audit and (duplicate or reason != 'no_box_overlap' and retained_records < MAX_AUDIT_KEPT_PAIRS):
                comparison.update(reason=reason, decision='suppress' if duplicate else 'no_suppression',
                                  representative_index=representative if duplicate else None)
                comparisons.append(comparison)
                retained_records += int(not duplicate)
            elif audit and reason != 'no_box_overlap':
                omitted += 1
            if duplicate:
                suppressed[candidate] = representative
                break
        else:
            kept.append(candidate)
    kept.sort()  # Preserve original detector order and stable output colors.
    report = dict(kept_indices=kept, suppressed_by=suppressed)
    if audit:
        output_indices = {original: index for index, original in enumerate(kept)}
        report['audit'] = dict(
            detections=[dict(detector_index=i, bounds=boxes[i].tolist(), quality_score=float(quality[i]),
                             reliable_core_count=int(valid[i].sum()), person_index=output_indices.get(i),
                             suppressed_by=suppressed[i]) for i in range(len(boxes))],
            kept_indices=kept, comparisons=comparisons, comparison_count=total,
            reason_counts=dict(reasons), omitted_kept_pairs=omitted,
            settings=dict(settings), index_note='D indices are candidates after box NMS/score filtering; '
                                               'P indices are surviving people in this cue/trial.')
    count('pmpose_duplicate_people_removed', len(boxes)-len(kept))
    return report


def surviving_poses(bounds, prediction, report, settings):
    """Keep the original detector order and resolve joints on frame-local copies."""
    from .pose_fragment_ownership import copied_fragments, withhold_copied_points
    kept = np.asarray(report['kept_indices'], dtype=np.intp)
    points, scores, probabilities = prediction
    boxes = [bounds[i] for i in kept]
    selected = points[kept], scores[kept], {k: v[kept] for k, v in probabilities.items()}
    fragments = copied_fragments(boxes, selected, settings)
    if fragments:
        withhold_copied_points(selected, fragments, boxes, settings)
        report['copied_fragments'] = fragments
        if 'audit' in report:
            report['audit']['copied_fragments'] = fragments
    return boxes, selected


class DeduplicatedPMPose:
    def __init__(self, pose, settings, refined=None):
        self.pose, self.settings, self.refined = pose, settings, refined

    def close(self):
        from .resident_models import release
        release(self.refined or self.pose)

    def mask_frame(self, image):
        return self.refined.mask_frame(image)

    def predict(self, image, bounds):
        return self.predict_many([(image, bounds)])[0]

    def predict_many(self, frames):
        from .pose_deduplication_audit import active, publish
        frames = list(frames)
        from .refinement_budget import begin
        begin(frames,self.refined.settings if self.refined else self.settings)
        for image, _ in frames:
            if (state := getattr(image, '_rf_state', None)) is not None:
                state.dedup_settings = self.settings
        with pipeline_timing('pmpose_first_pass'):
            from .rf_workflow import first_pass
            predictions = first_pass(self.pose, frames)
        if len(predictions) != len(frames):
            raise ValueError('PMPose returned an invalid deduplication frame count.')
        selected_frames, selected_predictions, reports, fallbacks = [], [], [], []
        for (image, bounds), prediction in zip(frames, predictions):
            from . import detection_phases as phases
            if phases.active(image) is not None:
                phases.pose(image, 'Initial keypoints (before deduplication)', bounds, prediction,
                            labels=[f'D{i}' for i in range(len(bounds))], reset=True)
            reserves = getattr(image, '_pose_reserves', {})
            confirmed = set()
            fallback = None
            from .pose_collision_recovery import recover
            prediction, recovery, used = recover(self.pose, image, bounds, prediction, self.settings)
            if recovery:
                phases.pose(image, 'After box-context / partial-pose recovery', bounds, prediction)
            confirmed.update(row['owner'] for row in recovery if row.get('accepted'))
            remaining = dict(self.settings, max_contact_attempts=max(0, self.settings['max_contact_attempts']-used))
            if (self.refined and getattr(self.refined, 'requires_second_pass', True)
                    and getattr(self.pose,'supports_rival_mask',False)):
                from .contact_pose import recover_pair
                recovered, recovered_pair = recover_pair(self.pose,image,bounds,prediction,reserves,remaining)
                if recovered_pair is not None:
                    owner, primary, reserve = recovered_pair
                    if reserves:
                        prediction = recovered
                        confirmed.add(reserve)
                        phases.pose(image, 'After contact pose recovery', bounds, prediction)
                    else:
                        # Both slots already passed NMS. Preserve the original SAM
                        # decision for both and offer the recovered pose only to a
                        # slot which would otherwise use maskless fallback.
                        fallback = owner,(reserve if owner==primary else primary),recovered
            fallbacks.append(fallback)
            state = getattr(image, '_rf_state', None)
            report = select(bounds, prediction, self.settings, audit=active(image), reserves=reserves,
                            confirmed=confirmed, independent=state.independent if state else ())
            if state:
                state.indices = report['kept_indices']
            if recovery:
                report['collision_recovery'] = recovery
                if 'audit' in report:
                    report['audit']['collision_recovery'] = recovery
            selected_bounds, selected = surviving_poses(bounds, prediction, report, self.settings)
            if state is not None:
                from .rf_pose_guard import guard
                guard(state, selected_bounds, selected, report)
            if phases.active(image) is not None:
                from .pose_fragment_ownership import describe
                notes = [{} for _ in selected_bounds]
                for fragment in report.get('copied_fragments', ()):
                    notes[fragment['person_index']]['status'] = describe(fragment)
                phases.pose(image, 'After pose deduplication', selected_bounds, selected,
                            labels=[f'P{i} (D{source})' for i, source in enumerate(report['kept_indices'])],
                            records=notes, reset=True)
            selected_frames.append((image, selected_bounds))
            selected_predictions.append(selected)
            reports.append(report)
        if self.refined and hasattr(self.refined, 'refine_many'):
            finals = self.refined.refine_many(selected_frames, selected_predictions)
        elif self.refined:
            finals = [self.refined.refine(image, bounds, prediction)
                      for (image,bounds),prediction in zip(selected_frames,selected_predictions)]
        else:
            finals = [(*prediction,None) for prediction in selected_predictions]
        for fallback, report, final, (image,bounds) in zip(fallbacks,reports,finals,frames):
            if fallback is None:
                continue
            owner,other,recovered = fallback
            keep = report['kept_indices']
            if owner not in keep:
                continue
            slot = keep.index(owner)
            record = final[3][slot]
            if record.get('overlap_mask'):
                if other not in keep:
                    continue
                alternate_slot = keep.index(other)
                if final[3][alternate_slot].get('overlap_mask'):
                    continue
                from .person_geometry import unpack_mask
                from .mask_candidates import inside
                l,t,r,b = record['bounds']
                mask = unpack_mask(record['overlap_mask'],r-l,b-t)
                established = final[0][slot] - [l,t]
                proposal = recovered[0][owner] - [l,t]
                if (inside(mask,established[:7]).sum() < 2 or inside(mask,proposal[:5]).any()
                        or np.linalg.norm(np.median(established[:5],axis=0)-np.median(proposal[:5],axis=0)) < 4):
                    continue
                slot = alternate_slot
                record = final[3][slot]
            l,t,r,b = bounds[keep[slot]]
            xy = recovered[0][owner]
            usable = ((xy >= [l,t]) & (xy < [r,b])).all(axis=1)
            final[0][slot] = np.where(usable[:,None],xy,-1)
            final[1][slot] = np.where(usable,recovered[1][owner],0)
            for key in final[2]:
                final[2][key][slot] = np.where(usable,recovered[2][key][owner],0)
            from .limb_ownership import maskless
            snapshot = (final[0].copy(), final[1].copy(), {k:v.copy() for k,v in final[2].items()})
            filtering = getattr(self.refined, 'mask_usage', {}).get('keypoint_filtering', True)
            removed = maskless(snapshot,slot,bounds[keep[slot]],image.size,final,self.settings) if filtering else []
            record['withheld_rival_joints'] = sorted(set(record.get('withheld_rival_joints', ())) | set(removed))
            record['contact_pose_recovered'] = True
            phases.refined_pose(image, 'After contact pose fallback', final, final[3])
        for final, report, (_, selected_bounds) in zip(finals, reports, selected_frames):
            if fragments := report.get('copied_fragments'):
                from .pose_fragment_ownership import withhold_copied_points
                withhold_copied_points(final, fragments, selected_bounds, self.settings)
                for fragment in fragments:
                    joints = fragment['withheld_indices']
                    if final[3] is not None and joints:
                        record = final[3][fragment['person_index']]
                        withheld = set(record.get('joint_ownership_withheld', ()))
                        record['joint_ownership_withheld'] = sorted(withheld.union(joints))
            if final[3] is not None:
                for slot, original in enumerate(report['kept_indices']):
                    attempts = [r for r in report.get('collision_recovery', ()) if r['owner'] == original]
                    if attempts:
                        final[3][slot]['collision_recovery'] = attempts
        for (image,_),report in zip(frames,reports):
            publish(image, report.get('audit'))
        return [(*final,report) for final,report in zip(finals,reports)]

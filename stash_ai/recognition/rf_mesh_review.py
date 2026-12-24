"""Bounded evaluation of SAM 3D Body projections. Keep only CPU geometry."""
from . import detection_phases
from .rf_mesh_quality import Candidate, coco, measure


def enabled(settings):
    if settings.get('rf_contact_mesh_anny'):
        return False
    return (settings.get('rf_contact_mesh_pose_ranking') or settings.get('rf_contact_mesh_keypoint_prompt')
            or settings.get('rf_contact_mesh_rgb_verification') or settings.get('rf_contact_mesh_joint_ranking')
            or settings.get('rf_contact_mesh_temporal') or mode(settings) != 'single')


def mode(settings):
    if settings.get('rf_contact_mesh_mask_conditioning'):
        return settings.get('rf_contact_mesh_mode', 'single')
    return 'single'


def evaluate(state, boxes, poses, confidence, masks, faces, results, source, refs, temporal):
    from .rf_contact_mesh import _coordinates, rasterize
    rows = []
    size = state.image.size
    for i, body in enumerate(results):
        xy = _coordinates(body, faces, size)
        plane = rasterize(xy, faces, size) if xy is not None else None
        joints = coco(body.get('pred_keypoints_2d'))
        metrics, score = measure(joints, plane, boxes[i], size, poses[i],
                                 confidence[i] if confidence is not None else None,
                                 poses[1-i] if len(poses) == 2 else None,
                                 getattr(state, 'part_labels', None), masks[i] if masks is not None else None,
                                 reference=refs.get(i),
                                 part_limbs=state.settings.get('rf_contact_parts_limb_check'),
                                 temporal=temporal.get(i))
        rows.append(Candidate(source, xy, plane, joints, metrics, score))
    return rows


def score(rows):
    if any(c.score is None for c in rows):
        return -1.
    # Prioritize the weaker person so that a good fit cannot conceal a poor one.
    return .5 * (min(c.score for c in rows) + sum(c.score for c in rows) / len(rows))


def full_support(rows):
    if len(rows)!=1 or rows[0].score is None:
        return False
    metrics = rows[0].metrics
    return (metrics.get('projection_valid', 1) > 0 and metrics.get('joints',0)>=.98 and metrics.get('limbs',0)>=.98 and metrics.get('rf',0)>=.95
            and min(metrics.values(),default=0)>=.95)


def references(state, boxes, poses, confidence, report, reserve):
    from .refinement_budget import budget
    from .rf_mesh_rgb import references as rgb, checked_confidence
    from . import rf_mesh_temporal
    temporal = rf_mesh_temporal.references(state, boxes, poses, report)
    refs = rgb(state, boxes, poses, budget(state.image, state.settings), reserve, report)
    return refs, temporal, checked_confidence(confidence, poses, refs, boxes)


def review(state, boxes, poses, masks, report, context, *, reserve, suspect):
    from . import sam_3d_body_passes
    from .refinement_budget import budget
    from .rf_mesh_pairs import combinations

    model = state.workflow.contact_mesh
    faces = model.estimator.faces
    camera = getattr(model.estimator, 'fov_estimator', None)
    policy = mode(state.settings) if masks is not None else 'single'
    allowance = budget(state.image, state.settings)
    refs, temporal, confidence = context
    groups = []
    comparison = report['mesh_comparison'] = dict(policy=policy, people=len(boxes),
        suspect=bool(suspect), second_jobs=0)

    def build(results, source):
        rows = evaluate(state, boxes, poses, confidence, masks, faces, results, source, refs, temporal)
        detection_phases.mesh_review(state.image, boxes, poses, rows, faces, camera.note if camera else '')
        return rows

    source = 'RF' if masks is not None else 'boxes'
    prompt = state.settings.get('rf_contact_mesh_keypoint_prompt') and confidence is not None
    if policy == 'single' and not prompt:
        results = model.infer(state.image, boxes, masks=masks)
        if len(results) != len(boxes):
            return None
        groups.append(build(results, source))
    else:
        with sam_3d_body_passes.shared(model, state.image, boxes, masks) as session:
            outputs = [session.run(masks is not None)]
            groups.append(build(sam_3d_body_passes.unpack(outputs[0]), source))
            first = combinations(groups, poses, state.image.size, False, {})
            retry = policy == 'dual' or suspect or not first or min(c.score for c in groups[0]) < .78
            if policy=='adaptive' and first and full_support(groups[0]):
                retry = False
                report['mesh_compare_skip'] = 'full_support'
            if policy != 'single' and retry:
                if allowance.remaining >= reserve + len(boxes) and allowance.admit('rf_mesh_compare', len(boxes)):
                    comparison['second_jobs'] = len(boxes)
                    outputs.append(session.run(False))
                    groups.append(build(sam_3d_body_passes.unpack(outputs[-1]), 'boxes'))
                    import numpy as np
                    differences = []
                    for left, right in zip(*groups,strict=True):
                        if left.plane is not None and right.plane is not None:
                            differences.append(float(np.count_nonzero(left.plane ^ right.plane) /
                                max(1,np.count_nonzero(left.plane | right.plane))))
                    if differences:
                        comparison['max_disagreement'] = round(max(differences),5)
                else:
                    report['mesh_compare_skip'] = 'budget'
            if prompt:
                from .rf_mesh_correction import correct
                correct(session, outputs, groups, poses, confidence, boxes, allowance, reserve, build, report)
    report['mesh_scores'] = [[c.summary() for c in group] for group in groups]
    ranked = combinations(groups, poses, state.image.size,
                          state.settings.get('rf_contact_mesh_joint_ranking'), report)
    if not ranked:
        return None
    _, chosen, planes = ranked[0]
    report['mesh_selected'] = [c.source for c in chosen]
    comparison['second_selected'] = bool(comparison['second_jobs'] and
                                         any(c.source.startswith('boxes') for c in chosen))
    if state.settings.get('rf_contact_mesh_multi_candidates'):
        # Keep CPU silhouettes only. All variants expire with this one cached pair.
        state.mesh_alternatives = [(tuple(c.source for c in row), planes)
                                   for quality, row, planes in ranked[:3] if quality >= ranked[0][0] - .15]
    if len(groups) > 1 or 'mesh_prompt' in report:
        detection_phases.mesh_review(state.image, boxes, poses, chosen, faces,
                                     camera.note if camera else '', 'Selected')
    return planes

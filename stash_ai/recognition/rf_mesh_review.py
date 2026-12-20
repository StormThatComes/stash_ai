"""Bounded evaluation of SAM 3D Body projections. Keep only CPU geometry."""
from . import detection_phases
from .rf_mesh_quality import Candidate, coco, measure


def enabled(settings):
    if settings.get('rf_contact_mesh_anny'):
        return False
    return (settings.get('rf_contact_mesh_pose_ranking') or settings.get('rf_contact_mesh_keypoint_prompt')
            or settings.get('rf_contact_mesh_rgb_verification') or mode(settings) != 'single')


def mode(settings):
    if settings.get('rf_contact_mesh_mask_conditioning'):
        return settings.get('rf_contact_mesh_mode', 'single')
    return 'single'


def evaluate(state, boxes, poses, confidence, masks, faces, results, source, refs):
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
                                 reference=refs.get(i))
        rows.append(Candidate(source, xy, plane, joints, metrics, score))
    return rows


def score(rows):
    if any(c.score is None for c in rows):
        return -1.
    # Prioritize the weaker person so that a good fit cannot conceal a poor one.
    return .5 * (min(c.score for c in rows) + sum(c.score for c in rows) / len(rows))


def select(groups, report):
    from .rf_contact_mesh import exclusive
    for rows in sorted(groups, key=score, reverse=True):
        if score(rows) >= 0 and exclusive([c.plane for c in rows], len(rows)) is not None:
            return rows


def review(state, boxes, poses, confidence, masks, report, *, reserve, suspect):
    from . import sam_3d_body_passes
    from .refinement_budget import budget

    model = state.workflow.contact_mesh
    faces = model.estimator.faces
    camera = getattr(model.estimator, 'fov_estimator', None)
    policy = mode(state.settings) if masks is not None else 'single'
    allowance = budget(state.image, state.settings)
    from .rf_mesh_rgb import references, checked_confidence
    refs = references(state, boxes, poses, allowance, reserve, report)
    confidence = checked_confidence(confidence, poses, refs, boxes)
    groups = []

    def build(results, source):
        rows = evaluate(state, boxes, poses, confidence, masks, faces, results, source, refs)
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
            first = select(groups, {})
            retry = policy == 'dual' or suspect or first is None or min(c.score for c in first) < .78
            if policy != 'single' and retry:
                if allowance.remaining >= reserve + len(boxes) and allowance.admit('rf_mesh_compare', len(boxes)):
                    outputs.append(session.run(False))
                    groups.append(build(sam_3d_body_passes.unpack(outputs[-1]), 'boxes'))
                else:
                    report['mesh_compare_skip'] = 'budget'
            if prompt:
                from .rf_mesh_correction import correct
                correct(session, outputs, groups, poses, confidence, boxes, allowance, reserve, build, report)
    report['mesh_scores'] = [[c.summary() for c in group] for group in groups]
    chosen = select(groups, report)
    if chosen is None:
        return None
    report['mesh_selected'] = [c.source for c in chosen]
    if len(groups) > 1 or 'mesh_prompt' in report:
        detection_phases.mesh_review(state.image, boxes, poses, chosen, faces,
                                     camera.note if camera else '', 'Selected')
    return [c.plane for c in chosen]

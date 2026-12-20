"""Bounded evaluation of SAM 3D Body projections. Keep only CPU geometry."""
from . import detection_phases
from .rf_mesh_quality import Candidate, coco, measure


def enabled(settings):
    return settings.get('rf_contact_mesh_pose_ranking', False) and not settings.get('rf_contact_mesh_anny')


def evaluate(state, boxes, poses, confidence, masks, faces, results, source):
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
                                 getattr(state, 'part_labels', None), masks[i] if masks is not None else None)
        rows.append(Candidate(source, xy, plane, joints, metrics, score))
    return rows


def review(state, boxes, poses, confidence, masks, report):
    model = state.workflow.contact_mesh
    results = model.infer(state.image, boxes, masks=masks)
    if len(results) != len(boxes):
        return None
    faces = model.estimator.faces
    source = 'RF' if masks is not None else 'boxes'
    rows = evaluate(state, boxes, poses, confidence, masks, faces, results, source)
    camera = getattr(model.estimator, 'fov_estimator', None)
    report['mesh_scores'] = [[c.summary() for c in rows]]
    detection_phases.mesh_review(state.image, boxes, poses, rows, faces, camera.note if camera else '')
    if any(c.score is None for c in rows):
        return None
    return [c.plane for c in rows]

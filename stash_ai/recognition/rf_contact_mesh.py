"""Project body fits for corroboration and SAM prompts. A mesh is never a foreground mask."""
import hashlib

import numpy as np

from . import rf_mesh_masks
from .refinement_budget import mesh_budget
from .sam_3d_body_assets import verify as verify


class Mesh:
    def __init__(self, config, device, *, estimate_fov=False):
        if not str(device).startswith('cuda'):
            raise ValueError('rf_contact_mesh requires CUDA for SAM 3D Body.')
        from .sam_3d_body_loader import load
        self.device = device
        self.estimator = load(config, device)
        if estimate_fov:
            from .sam_3d_body_fov import MoGeFov
            from .profiling import pipeline_timing
            with pipeline_timing('contact_fov_load'):
                self.estimator.fov_estimator = MoGeFov(config, device)

    def resident_modules(self):
        from .contact_residency import modules, release_batch
        release_batch(self.estimator)
        return modules(self.estimator)

    def options(self, image, boxes, masks):
        options = {}
        if masks is not None:
            from .detection_phases import rf_mesh_inputs
            encoder = self.estimator.cfg.MODEL.PROMPT_ENCODER
            if encoder.get('MASK_EMBED_TYPE') is None or encoder.get('MASK_PROMPT', 'v1') != 'v1':
                raise ValueError('This SAM 3D Body checkpoint lacks v1 mask conditioning. '
                                 'Disable pose.mask.rf_contact_mesh_mask_conditioning.')
            options.update(masks=masks, use_mask=True)
            rf_mesh_inputs(image, boxes, masks)
        return options

    def infer(self, image, boxes, *, masks=None):
        options = self.options(image, boxes, masks)
        import torch
        from .sam_3d_body_notices import torchscript_notices
        with image.convert('RGB') as frame, torch.cuda.device(self.device), torch.inference_mode(), torchscript_notices():
            from .contact_profile import forward
            with forward('sam3d', self.device):
                return self.estimator.process_one_image(
                    np.array(frame), bboxes=np.asarray(boxes, dtype=np.float32), inference_type='body', **options)

    def predict(self, image, boxes, *, masks=None):
        results = self.infer(image, boxes, masks=masks)
        if len(results) != len(boxes):
            return None
        faces = self.estimator.faces
        coords = [_coordinates(r, faces, image.size) for r in results]
        camera = getattr(self.estimator, 'fov_estimator', None)
        return surfaces(image, boxes, coords, faces, 'SAM 3D Body', camera=camera.note if camera else '')


def _coordinates(body, faces, size):
    """Project triangles at bounded resolution, rejecting nonfinite or behind-camera fits."""
    vertices = np.asarray(body['pred_vertices'], dtype=np.float64)
    camera = np.asarray(body['pred_cam_t']).reshape(-1)
    f = np.asarray(body['focal_length']).reshape(-1)
    faces = np.asarray(faces)
    if (vertices.ndim != 2 or vertices.shape[1] != 3 or camera.size != 3 or f.size != 1
            or not np.isfinite(f).all() or f[0] <= 0 or faces.ndim != 2 or faces.shape[1] != 3
            or not faces.size or faces.min() < 0 or faces.max() >= len(vertices)):
        return None
    xyz = vertices + camera
    if not np.isfinite(xyz).all() or np.any(xyz[:, 2] <= 0):
        return None
    return xyz[:, :2] / xyz[:, 2:] * f[0] + np.asarray(size) / 2


def project(body, faces, size):
    xy = _coordinates(body, faces, size)
    return rasterize(xy, faces, size) if xy is not None else None


def surfaces(image, boxes, points, faces, backend, *, camera=''):
    from .detection_phases import rf_mesh
    shapes = [rasterize(xy, faces, image.size) if xy is not None else None for xy in points]
    rf_mesh(image, boxes, points, faces, shapes, backend, camera=camera)
    return shapes


def rasterize(xy, faces, size):
    import cv2
    scale = min(1., 512 / max(size))
    w, h = [max(1, round(d * scale)) for d in size]
    xy = xy * scale
    if not np.isfinite(xy).all() or np.abs(xy).max() > 8 * max(w, h):
        return None
    projected = np.zeros((h, w), np.uint8)
    for triangle in np.rint(xy).astype(np.int32)[faces]:
        cv2.fillConvexPoly(projected, triangle, 1)
    return projected.astype(bool)


def evidence(state, boxes, report, *, reserve=0, poses=None, masks=None, confidence=None, suspect=False):
    """One pair per cue. Keep pose confirmation jobs available."""
    key = tuple(tuple(box) for box in boxes)
    state = getattr(state, 'contact_source', state)
    inputs = {}
    if rf_mesh_masks.enabled(state):
        planes, reason = rf_mesh_masks.prepare(state.image.size, boxes, masks, poses)
        report['mesh_conditioning'] = reason
        if planes is not None:
            inputs['masks'] = planes
            # Reuse a fit only for the same ordered (box, mask) pairs, including reversed order.
            key = tuple((box, hashlib.sha256(np.packbits(plane)).digest())
                        for box, plane in zip(key, planes, strict=True))
    from . import rf_mesh_review
    ranked = poses is not None and rf_mesh_review.enabled(state.settings)
    if ranked:
        def identity(i):
            xy, valid = poses[i]
            return (key[i], valid.tobytes(), xy[valid].tobytes(),
                    None if confidence is None or confidence[i] is None else confidence[i][valid].tobytes())
        key = tuple(identity(i) for i in range(len(boxes)))
    report['mesh_backend'] = 'anny' if state.settings.get('rf_contact_mesh_anny') else 'sam3d'
    if hasattr(state, 'mesh_fit'):
        report['fov_used'] = getattr(state, 'mesh_fov_used', False)
        previous, fit = state.mesh_fit
        if key == previous[::-1] and key != previous:
            report['mesh'] = 'cached' if fit is not None else 'ambiguous'
            return fit[::-1] if fit is not None else None
        if previous != key:
            report['mesh'] = 'other_pair'
            return None
        report['mesh'] = 'cached' if fit is not None else 'ambiguous'
        return fit
    rig = state.settings.get('rf_contact_mesh_anny')
    if rig:
        from .rf_contact_anny import Anny, usable
        if poses is None or not all(usable(*pose) for pose in poses):
            from .rf_mesh_audit import skipped
            for box in boxes:
                skipped(state, box, 'ANNY requires a measured torso')
            report['mesh'] = 'insufficient_pose'
            return None
    allowance = mesh_budget(state)
    fov = not rig and state.settings.get('rf_contact_mesh_fov', False)
    required = reserve + len(boxes) + int(fov)
    if allowance.remaining < required or not allowance.admit('rf_contact_mesh', len(boxes)):
        from .rf_mesh_audit import skipped
        report.update(required_jobs=required, remaining_jobs=allowance.remaining, reserved_jobs=reserve)
        for box in boxes:
            skipped(state, box, f'budget needs {required} jobs, {reserve} reserved', budget_blocked=True)
        report['mesh'] = 'budget'
        return None
    if rig and not hasattr(state, 'mesh_allowance'):
        from .profiling import pipeline_count
        pipeline_count('contact_anny_units', len(boxes))
    if fov:
        allowance.admit('rf_contact_mesh_fov', 1)
    w = state.workflow
    if rig:
        if w.contact_mesh is None:
            w.contact_mesh = Anny()
        result = exclusive(w.contact_mesh.predict(state.image, boxes, poses=poses), len(boxes))
    else:
        from .contact_cache import fit
        result = fit(state, boxes, inputs.get('masks'), poses, confidence, report, allowance=allowance,
                     reserve=reserve, suspect=suspect, fov=fov, ranked=ranked)
    state.mesh_fit = key, result
    state.mesh_boxes = tuple(tuple(box) for box in boxes)
    report['mesh'] = 'ambiguous' if result is None else 'single' if len(result) == 1 else 'distinct'
    return result


def exclusive(shapes, count):
    if not shapes or len(shapes) != count or any(m is None or m.sum() < 32 for m in shapes):
        result = None
    elif len(shapes) == 1:
        result = shapes
    else:
        import cv2
        margin = max(1, round(.015 * max(shapes[0].shape)))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * margin + 1,) * 2)
        padded = [cv2.dilate(m.astype(np.uint8), kernel).astype(bool) for m in shapes]
        exclusive = [m & ~padded[1-i] for i, m in enumerate(shapes)]
        # Shared projections have unknown depth ordering. Require two independent fits.
        result = exclusive if all(e.sum() >= .30 * m.sum() for e, m in zip(exclusive, shapes)) else None
    return result


def _plane(mask, target):
    import cv2
    return cv2.resize(mask.astype(np.uint8), target.shape[::-1], interpolation=cv2.INTER_NEAREST).astype(bool)


def _cost(pair, fit):
    total = 0.
    for i, proposal in enumerate(pair.proposals):
        mask = _plane(proposal.mask, fit[i])
        if (mask & fit[i]).sum() < .55 * fit[i].sum():
            return None
        total += float((mask & fit[1-i]).sum() / fit[1-i].sum())
    return total


def choose(state, ranked, report, *, original=None, replaced=()):
    """Only break near ties. Stronger core or chain evidence always wins."""
    first, a = ranked[0]
    if len(ranked) < 2:
        return a
    second, b = ranked[1]
    if first[0] != second[0] or first[1]-second[1] > .05 or abs(first[2]-second[2]) > .12:
        report['mesh_rank_skip'] = 'clear_winner'
        return a
    masks = rf_mesh_masks.consensus(a, b) if rf_mesh_masks.enabled(state) else None
    poses = confidence = None
    if original is not None and len(replaced) == 2:
        from .prompt_recovery import eligible
        valid = eligible(*original[:3], [r['bounds'] for r in original[3]], state.settings)[0]
        poses = [(original[0][j], valid[j]) for j in replaced]
        confidence = [original[1][j] for j in replaced]
    fit = evidence(state, [p.extent() for p in a.proposals], report, reserve=2, masks=masks,
                   poses=poses, confidence=confidence)
    if fit is not None:
        costs = [_cost(pair, fit) for pair in (a, b)]
        report['mesh_spill'] = costs
        if None not in costs and costs[0] - costs[1] >= .10:
            report['mesh'] = 'preferred_alternative'
            return b
    return a


def conflicts(check, i, before, after, report):
    """Veto a subtraction concentrated on a well anchored, exclusive own projection."""
    if len(check.bounds) != 2:
        return False
    poses = list(zip(check.xy, check.valid))
    masks = rf_mesh_masks.for_people(check.state, i, before, range(2))
    fit = evidence(check.state, check.bounds, report, poses=poses, masks=masks,
                   confidence=getattr(check, 'confidence', None))
    if fit is None:
        return False
    from .mask_cleanup import inside
    for j in (0, 1):
        xy = check.xy[j, check.valid[j]]
        scaled = xy * np.asarray(fit[j].shape[::-1]) / check.state.image.size
        if inside(fit[j], scaled).sum() < max(3, .5 * len(xy)):
            return False
    own, peer = fit[i], fit[1-i]
    covered = _plane(before, own) & own
    removed = _plane(before & ~after, own)
    return bool(covered.sum() >= .55 * own.sum() and (removed & covered).sum() >= .2 * covered.sum()
                and (removed & covered).sum() > 2 * (removed & peer).sum())

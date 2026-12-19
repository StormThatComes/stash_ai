"""Project body fits for corroboration and SAM prompts. A mesh is never a foreground mask."""
import hashlib

import numpy as np

from .refinement_budget import budget

# Official facebook/sam-3d-body-dinov3 LFS objects. The small YAML is a Git blob.
CHECKPOINT = 'b5a2f9d305dd02626b967aa2e86021fba07065df66ce7a7e00ffb9664f150abf'
MHR = '352e271a6c42729c68554ceaea0c955e866970160c31e35506d782dc0f7377bc'
CONFIG = 'c43c46e52f41c76094a6fdfe12aee0348213a82b'


def verify(root):
    for name, digest in [('model.ckpt', CHECKPOINT), ('assets/mhr_model.pt', MHR), ('model_config.yaml', CONFIG)]:
        path = root / name
        if not path.is_file():
            raise ValueError(f'Install the official SAM 3D Body DINOv3 files locally. Missing {path}')
        with path.open('rb') as stream:
            if name.endswith('.yaml'):
                h = hashlib.sha1(f'blob {path.stat().st_size}\0'.encode(), usedforsecurity=False)
                h.update(stream.read(1024 * 1024))
                actual = h.hexdigest()
            else:
                actual = hashlib.file_digest(stream, 'sha256').hexdigest()
        if actual != digest:
            raise ValueError(f'Unrecognized SAM 3D Body asset {name}')


class Mesh:
    def __init__(self, config, device):
        if not str(device).startswith('cuda'):
            raise ValueError('rf_contact_mesh requires CUDA for SAM 3D Body.')
        root = config.model_dir / 'sam_3d_body_dinov3'
        verify(root)
        try:
            from sam_3d_body import SAM3DBodyEstimator, load_sam_3d_body
        except ImportError as exc:
            raise RuntimeError('Install the official sam_3d_body package and its dependencies.') from exc
        self.device = device
        model, cfg = load_sam_3d_body(checkpoint_path=str(root / 'model.ckpt'), device=device,
                                      mhr_path=str(root / 'assets/mhr_model.pt'))
        self.estimator = SAM3DBodyEstimator(model, cfg)

    def predict(self, image, boxes):
        import torch
        with image.convert('RGB') as frame, torch.cuda.device(self.device), torch.inference_mode():
            results = self.estimator.process_one_image(
                np.array(frame), bboxes=np.asarray(boxes, dtype=np.float32), inference_type='body')
        if len(results) != len(boxes):
            return None
        faces = self.estimator.faces
        coords = [_coordinates(r, faces, image.size) for r in results]
        return surfaces(image, boxes, coords, faces, 'SAM 3D Body')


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


def surfaces(image, boxes, points, faces, backend):
    from .detection_phases import rf_mesh
    shapes = [rasterize(xy, faces, image.size) if xy is not None else None for xy in points]
    rf_mesh(image, boxes, points, faces, shapes, backend)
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


def evidence(state, boxes, report, *, reserve=0, poses=None):
    """One fit of up to two bodies per cue. Keep pose confirmation jobs available."""
    key = tuple(tuple(box) for box in boxes)
    state = getattr(state, 'contact_source', state)
    if hasattr(state, 'mesh_fit'):
        previous, fit = state.mesh_fit
        if key == previous[::-1] and key != previous:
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
            report['mesh'] = 'insufficient_pose'
            return None
    allowance = budget(state.image, state.settings)
    if allowance.remaining < reserve + len(boxes) or not allowance.admit('rf_contact_mesh', len(boxes)):
        report['mesh'] = 'budget'
        return None
    w = state.workflow
    if w.contact_mesh is None:
        w.contact_mesh = Anny() if rig else Mesh(w.config, w.device)
    shapes = (w.contact_mesh.predict(state.image, boxes, poses=poses) if rig
              else w.contact_mesh.predict(state.image, boxes))
    if not shapes or len(shapes) != len(boxes) or any(m is None or m.sum() < 32 for m in shapes):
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
    state.mesh_fit = key, result
    report['mesh'] = 'ambiguous' if result is None else 'single' if len(result) == 1 else 'distinct'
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


def choose(state, ranked, report):
    """Only break near ties. Stronger core or chain evidence always wins."""
    first, a = ranked[0]
    if len(ranked) < 2:
        return a
    second, b = ranked[1]
    if first[0] != second[0] or first[1]-second[1] > .05 or abs(first[2]-second[2]) > .12:
        return a
    fit = evidence(state, [p.extent() for p in a.proposals], report, reserve=2)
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
    fit = evidence(check.state, check.bounds, report, poses=poses)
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

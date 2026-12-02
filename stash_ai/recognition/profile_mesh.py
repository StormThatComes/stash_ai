"""3DDFA-V2 profile recovery and independent corroboration of MediaPipe surfaces."""
from contextlib import nullcontext
from io import BytesIO

import numpy as np

from .face_contour import expected_anchors, profile_direction, surface_region
from .visibility import VisibilityGeometryError


def prepare_profile(image, item):
    """Sample the upstream box ROI directly from real cue pixels in the upright frame."""
    from PIL import Image
    affine = np.asarray(item.affine).reshape(2, 3)
    _, _, width, height = item.face.box
    old_size = (width + height) / 2
    scale = np.linalg.norm(affine[:, 0])
    side = max(1, int(old_size * 1.58)) / scale
    origin = np.array([128., 128. + .14*old_size/scale]) - side/2
    step = side / 120
    transform = np.column_stack((affine[:, :2]*step, affine[:, :2] @ origin + affine[:, 2]))
    # Batch preparation owns the small ROI after the caller releases the cue image.
    source = nullcontext(image) if image.mode == 'RGB' else image.convert('RGB')
    with source as rgb, rgb.transform((120, 120), Image.Transform.AFFINE,
            tuple(transform.ravel()), resample=Image.Resampling.BILINEAR) as crop:
        bgr = np.array(crop)[:, :, ::-1].copy()
    return bgr, origin, step


class ProfileMesh:
    def __init__(self, config, paths):
        from .models import ASSETS, PROFILE_ASSETS, ensure_assets, verified_bytes
        from .runtime import session
        from .portrait_threads import native_threads
        from .expression_onnx import check_io
        missing = [key for key in PROFILE_ASSETS if key not in paths]
        if missing:
            paths = {**{k:paths[k] for k in PROFILE_ASSETS if k in paths}, **ensure_assets(config, keys=missing)}
        key, basis_key = PROFILE_ASSETS
        blob = verified_bytes(paths[key], ASSETS[key])
        self.session, _ = session(config, blob, cpu_threads=native_threads(config))
        check_io(self.session, 'input', (None, 3, 120, 120), {'params': (None, 62)})
        with np.load(BytesIO(verified_bytes(paths[basis_key], ASSETS[basis_key])), allow_pickle=False) as data:
            self.mean = data['u'][:, 0]
            self.shape, self.expression = data['w_shp'], data['w_exp']
            self.indices = data['keypoints'].reshape(68, 3)[:, 0] // 3

    def region(self, item, *, candidate=None):
        bgr, origin, step = item.profile_input
        blob = bgr.transpose(2, 0, 1)[None].astype(np.float32)
        # This export includes pixel normalization and parameter de-normalization.
        params = self.session.run(['params'], {'input': np.ascontiguousarray(blob)})[0]
        if params.shape != (1, 62) or not np.isfinite(params).all():
            raise VisibilityGeometryError('3DDFA returned invalid face parameters.')
        camera = params[0, :12].reshape(3, 4)
        axes = camera[:2, :3]
        normal = np.cross(axes[0], axes[1])
        standalone = (bool(profile_direction(expected_anchors(item)))
                      and abs(normal[0]) >= .75 * max(1.e-12, np.linalg.norm(normal)))
        if not standalone and candidate is None:
            raise VisibilityGeometryError('3DDFA did not confirm a large-yaw profile.')
        vertices = (self.mean + np.einsum('ij,j->i', self.shape, params[0, 12:52])
                    + np.einsum('ij,j->i', self.expression, params[0, 52:])).reshape(-1, 3)
        projected = vertices @ camera[:, :3].T + camera[:, 3]
        xy = (projected[:, :2] * [1., -1.] + [-1., 120.]) * step + origin
        marks = xy[self.indices]
        anchors = np.array([marks[[36,39]].mean(axis=0), marks[[42,45]].mean(axis=0),
                            marks[30], marks[48], marks[54]])
        depth = projected[self.indices, 2]
        near = int(depth[[42,45]].mean() > depth[[36,39]].mean())
        return surface_region(xy, anchors, near, item, '3ddfa_v2', display_points=marks,
                              candidate=candidate, standalone=standalone)

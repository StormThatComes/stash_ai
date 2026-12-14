"""Independent facial surface geometry; FaceOcc logits never choose its area."""
from dataclasses import asdict, dataclass

import numpy as np

from .visibility import VisibilityError, VisibilityGeometryError

BASE_PRESENCE_MEAN_ERROR = .08
BASE_PRESENCE_ANCHOR_ERROR = .15
MIN_PRESENCE_BOX_IOU = .65
PRESENCE_MARGIN_LOGIT = -1.
PRESENCE_MARGIN_IOU_START = .75
PRESENCE_MARGIN_IOU_FULL = .85
MAX_ANCHOR_TOLERANCE_GAIN = .5
MODERATE_PRESENCE_LOGIT = -2.
CLOSE_BOX_IOU = .80
SINGLE_OUTLIER_LIMIT = .20
ALL_CLOSE_MEAN_LIMIT = .10
ALL_CLOSE_MAX_LIMIT = .12
SURFACE_DETECTOR_MEAN_LIMIT = .15
SURFACE_DETECTOR_MAX_LIMIT = .25


@dataclass(frozen=True)
class PresenceFit:
    """Independent five-point evidence for a MediaPipe candidate with a negative presence logit."""
    logit: float
    mean_error: float
    max_error: float
    box_iou: float
    isolated: bool

    def error_limits(self):
        # Near the zero-logit presence cutoff, strong box overlap can support
        # a slightly larger error on the five independently predicted anchors.
        presence_weight = min(1., max(0., (self.logit - PRESENCE_MARGIN_LOGIT) / -PRESENCE_MARGIN_LOGIT))
        overlap_weight = min(1., max(0., (self.box_iou - PRESENCE_MARGIN_IOU_START)
                                       / (PRESENCE_MARGIN_IOU_FULL - PRESENCE_MARGIN_IOU_START)))
        scale = 1. + MAX_ANCHOR_TOLERANCE_GAIN * presence_weight * overlap_weight
        return BASE_PRESENCE_MEAN_ERROR * scale, BASE_PRESENCE_ANCHOR_ERROR * scale

    @property
    def best_four_mean(self):
        return (5 * self.mean_error - self.max_error) / 4

    @property
    def best_four_limit(self):
        return .06 if self.logit >= MODERATE_PRESENCE_LOGIT else .04

    def direct_rule(self):
        if not self.isolated or self.box_iou < MIN_PRESENCE_BOX_IOU:
            return ''
        mean_limit, max_limit = self.error_limits()
        if self.mean_error <= mean_limit and self.max_error <= max_limit:
            return 'five_anchor_presence_recovery'
        if self.box_iou >= CLOSE_BOX_IOU:
            if self.best_four_mean <= self.best_four_limit and self.max_error <= SINGLE_OUTLIER_LIMIT:
                return 'four_close_anchors'
            if (self.logit >= MODERATE_PRESENCE_LOGIT and self.mean_error <= ALL_CLOSE_MEAN_LIMIT
                    and self.max_error <= ALL_CLOSE_MAX_LIMIT):
                return 'all_anchors_close'
        return ''

    def accepted(self):
        return bool(self.direct_rule())

    def comparison_blocker(self):
        if not self.isolated:
            return 'crop isolation unconfirmed'
        if self.logit >= MODERATE_PRESENCE_LOGIT:
            min_iou, mean_limit, max_limit = .75, .16, .28
        else:
            # Apply the same detector error limits to this candidate and its witness.
            min_iou, mean_limit, max_limit = CLOSE_BOX_IOU, SURFACE_DETECTOR_MEAN_LIMIT, SURFACE_DETECTOR_MAX_LIMIT
        if self.box_iou < min_iou:
            return f'contour box IoU {self.box_iou:.3f} below {min_iou:.2f}'
        if self.mean_error > mean_limit:
            return f'mean anchor error {self.mean_error:.2%} above {mean_limit:.0%}'
        if self.max_error > max_limit:
            return f'worst anchor error {self.max_error:.2%} above {max_limit:.0%}'
        return ''

    def record(self):
        mean_limit, max_limit = self.error_limits()
        return dict(asdict(self), mean_error_limit=mean_limit, max_error_limit=max_limit,
                    best_four_mean=self.best_four_mean, best_four_mean_limit=self.best_four_limit,
                    single_outlier_limit=SINGLE_OUTLIER_LIMIT, single_outlier_min_box_iou=CLOSE_BOX_IOU,
                    direct_rule=self.direct_rule())

    def caption(self):
        mean_limit, max_limit = self.error_limits()
        ownership = 'isolated crop' if self.isolated else 'crop isolation unconfirmed'
        extra = ''
        if self.isolated:
            extra = (f', four best mean {self.best_four_mean:.1%} (limit {self.best_four_limit:.0%}'
                     f' with worst of five at most {SINGLE_OUTLIER_LIMIT:.0%} and box IoU at least {CLOSE_BOX_IOU:.2f})')
            if self.logit >= MODERATE_PRESENCE_LOGIT:
                extra += (f', at the same box IoU all five may also qualify with mean at most'
                          f' {ALL_CLOSE_MEAN_LIMIT:.0%} and max {ALL_CLOSE_MAX_LIMIT:.0%}')
        return (f'five-anchor error in eye-to-mouth spans: mean {self.mean_error:.1%} (limit {mean_limit:.1%}), '
                f'max {self.max_error:.1%} (limit {max_limit:.1%}), '
                f'box IoU {self.box_iou:.2f} (min {MIN_PRESENCE_BOX_IOU:g}), {ownership}{extra}')


@dataclass
class Region:
    mask: np.ndarray
    total: int
    support: np.ndarray
    method: str
    reason: str = ''
    outline: list | None = None
    landmarks: np.ndarray | None = None
    association: str = ''
    presence_fit: PresenceFit | None = None
    comparison: dict | None = None

    def record(self):
        record = {'region_method': self.method, 'region_fallback_reason': self.reason}
        if self.association:
            record['mesh_association'] = self.association
        if self.presence_fit is not None:
            record['mesh_presence_fit'] = self.presence_fit.record()
        if self.comparison is not None:
            record['mesh_surface_comparison'] = self.comparison
        return record


def real_pixels(affine, size):
    y, x = np.indices((256, 256), dtype=np.float64) + .5
    a, b, c, d, e, f = affine
    return ((a*x+b*y+c >= 0) & (a*x+b*y+c < size[0])
            & (d*x+e*y+f >= 0) & (d*x+e*y+f < size[1]))


def prepare(image, face, *, scale_factor=1.5):
    """Box-centered upright input; no ellipse fit, mask or area is required."""
    from PIL import Image
    from .face_frame import pose_axis
    from .visibility import _constants
    (cosine, sine), _ = pose_axis(face.landmarks, coincident_profile=True)
    x, y, width, height = face.box
    side = max(width, height) * scale_factor
    scale = side / 256
    cx, cy = x+width/2, y+height/2
    affine = (scale*cosine, -scale*sine, cx-side/2*(cosine-sine),
              scale*sine, scale*cosine, cy-side/2*(sine+cosine))
    with image.convert('RGB') as rgb, rgb.transform((256,256), Image.Transform.AFFINE,
            affine, resample=Image.Resampling.BILINEAR) as crop:
        pixels = np.asarray(crop, dtype=np.float32)/255.
    mean, std, _, _ = _constants()
    blob = np.ascontiguousarray(((pixels-mean)/std).transpose(2,0,1)[None])
    return blob, None, 0, affine


def mesh_region(points, presence, item):
    """Project a bounded mesh surface envelope, including the nose in profiles.

    Keep xyz, but count projected pixels only once: the far side of a profile
    must not contribute a second facial area. The envelope is deliberately
    independent of segmentation, including any externally occluded surface.
    """
    points = np.asarray(points, dtype=np.float64).reshape(478, 3)
    if not np.isfinite(points).all() or not np.isfinite(presence):
        raise VisibilityGeometryError('Mesh returned non-finite landmarks or presence.')
    anchors = np.array([(points[33]+points[133])/2, (points[362]+points[263])/2,
                        points[1], points[61], points[291]])
    near_eye = int(anchors[1, 2] < anchors[0, 2])
    return surface_region(points[:468, :2], anchors[:, :2], near_eye, item, 'mesh',
                          display_points=points[:, :2], presence=presence)


def expected_anchors(item):
    import cv2
    inverse = cv2.invertAffineTransform(np.asarray(item.affine, dtype=float).reshape(2, 3))
    return (np.asarray(item.face.landmarks)+.5) @ inverse[:, :2].T + inverse[:, 2]


def profile_direction(anchors):
    eyes = anchors[:2].mean(axis=0)
    span = max(1., np.linalg.norm(anchors[3:].mean(axis=0)-eyes))
    offset = anchors[2, 0] - eyes[0]
    if abs(offset) < max(.22*span, .45*abs(anchors[1, 0]-anchors[0, 0])):
        return 0
    return int(np.sign(offset))


def contour_box_iou(box, outline):
    x, y, w, h = box
    low, high = outline.min(axis=0), outline.max(axis=0)
    intersection = np.prod(np.maximum(0., np.minimum(high, (x+w, y+h))-np.maximum(low, (x,y))))
    return float(intersection / (w*h + np.prod(high-low) - intersection))


def paired_errors(anchors, expected, span, mean_limit, max_limit):
    # Reverse both anatomical pairs together for detectors with the opposite
    # left/right convention. The nose and all five distances must contribute.
    errors = [np.linalg.norm(anchors-reference, axis=1) / span
              for reference in (expected, expected[[1, 0, 2, 4, 3]])]
    return min(errors, key=lambda e: max(e.mean()/mean_limit, e.max()/max_limit))


def detector_span(expected):
    return max(1., np.linalg.norm(expected[:2].mean(axis=0)-expected[3:].mean(axis=0)))


def presence_fit(face, anchors, expected, outline, logit):
    best = paired_errors(anchors, expected, detector_span(expected), BASE_PRESENCE_MEAN_ERROR, BASE_PRESENCE_ANCHOR_ERROR)
    return PresenceFit(float(logit), float(best.mean()), float(best.max()),
                       contour_box_iou(face.box, outline), getattr(face, 'mesh_isolated', False))


def associate(face, anchors, expected, near_eye, outline, method):
    # Compare four of five landmarks by default. Keep the anatomical pairing
    # for the visible-side check, even where points exchange horizontal order.
    scale = max(1., np.linalg.norm(expected[3:].mean(axis=0)-expected[:2].mean(axis=0)))
    delta = np.empty(5)
    delta[2] = np.linalg.norm(anchors[2]-expected[2])
    for start in (0, 3):
        pair = anchors[start:start+2]
        reference = expected[start:start+2]
        delta[start:start+2] = np.linalg.norm(
            pair[np.argsort(pair[:, 0])] - reference[np.argsort(reference[:, 0])], axis=1)
    inliers = np.sort(delta / scale)[:4]
    standard = np.mean(inliers) <= .22 and np.max(inliers) <= .45
    association = 'four_anchors'
    if not standard or method == '3ddfa_v2':
        direction = profile_direction(expected)
        same_profile = direction and direction == profile_direction(anchors)
        near = anchors[[near_eye, 2, 3+near_eye]]
        # Detector conventions may reverse left and right; the eye and corner
        # must still come from the same side, with the nose independently close.
        near_error = min(np.linalg.norm(near-expected[[i, 2, 3+i]], axis=1).max() for i in (0, 1))
        owned = getattr(face, 'mesh_isolated', False) and same_profile and contour_box_iou(face.box, outline) >= .5
        if not owned or (not standard and near_error > .22*scale):
            raise VisibilityGeometryError('Mesh disagrees with the selected face landmarks.')
        if not standard:
            association = 'visible_profile_side'
    return association


class MeshNeedsConfirmation(VisibilityGeometryError):
    """A bounded MediaPipe surface that requires an independent ownership check."""
    def __init__(self, region, projection, anchors):
        super().__init__('Mesh did not confirm face presence.')
        self.region, self.projection, self.anchors = region, projection, anchors
        fit = region.presence_fit
        self.diagnostics.update(mesh_presence_logit=fit.logit, mesh_presence_fit=fit.record())

    def confirm(self, witness, projection, anchors, expected, box_iou):
        # Both masks include the full surface, even where it extends beyond source pixels.
        intersection = np.count_nonzero(self.projection & projection)
        iou = intersection / (self.region.total + witness.total - intersection)
        span = detector_span(expected)
        detector = paired_errors(anchors, expected, span, SURFACE_DETECTOR_MEAN_LIMIT, SURFACE_DETECTOR_MAX_LIMIT)
        models = paired_errors(anchors, self.anchors, span, .12, .22)
        source = min(self.region.mask.sum()/self.region.total, witness.mask.sum()/witness.total)
        evidence = dict(contour_iou=float(iou), witness_box_iou=box_iou, source_fraction=float(source),
                        detector_mean=float(detector.mean()), detector_max=float(detector.max()),
                        model_mean=float(models.mean()), model_max=float(models.max()))
        if (iou < .75 or box_iou < .70 or source == 0
                or detector.mean() > SURFACE_DETECTOR_MEAN_LIMIT or detector.max() > SURFACE_DETECTOR_MAX_LIMIT
                or models.mean() > .12 or models.max() > .22):
            error = VisibilityGeometryError('3DDFA and MediaPipe did not corroborate the selected face.')
            error.diagnostics['mesh_surface_comparison'] = evidence
            raise error
        self.region.association = 'mediapipe_3ddfa_contour_agreement'
        self.region.comparison = evidence
        return self.region


def surface_region(xy, anchors, near_eye, item, method, *, display_points, presence=None,
                   candidate=None, standalone=True):
    """Validate model and detector ownership in one coordinate system before scoring."""
    import cv2
    affine = np.asarray(item.affine).reshape(2, 3)
    expected = expected_anchors(item)
    # A finite but absurd coordinate cannot safely be rasterized or displayed.
    if not np.isfinite(xy).all() or np.max(np.abs(xy)) > 4096:
        raise VisibilityGeometryError('Mesh returned coordinates outside the supported crop range.')
    hull = cv2.convexHull(xy.astype('float32')).reshape(-1, 2)
    outline = np.vstack((hull, hull[:1])) @ affine[:, :2].T + affine[:, 2]
    fit = presence_fit(item.face, anchors, expected, outline, presence) if presence is not None and presence < 0 else None
    attempts = getattr(item, 'mesh_attempts', None)
    if attempts is not None:
        attempts.append(dict(method=method, outline=outline.tolist(),
                             anchors=(anchors @ affine[:, :2].T + affine[:, 2]).tolist(),
                             detector=item.face.landmarks, presence=presence, presence_fit=fit))
    rule = fit.direct_rule() if fit is not None else ''
    pending = fit is not None and not rule
    if pending:
        blocker = fit.comparison_blocker()
        if blocker or getattr(item, 'profile_input', None) is None:
            error = VisibilityGeometryError('Mesh did not confirm face presence.')
            error.diagnostics.update(mesh_presence_logit=presence, mesh_presence_fit=fit.record())
            if blocker:
                error.diagnostics['mesh_comparison_blocker'] = blocker
            raise error
    if (hull < 1).any() or (hull > 255).any():
        raise VisibilityGeometryError('Mesh contour extends outside the model crop.')
    mask = np.zeros((256, 256), np.uint8)
    cv2.fillConvexPoly(mask, np.rint((hull-.5)*256).astype('int32'), 1, shift=8)
    total = int(mask.sum())
    # Reject collapsed or implausibly enlarged surfaces, independently of logits.
    if not .02*256**2 <= total <= .85*256**2:
        raise VisibilityGeometryError('Mesh contour has implausible facial area.')
    real = real_pixels(item.affine, item.source_size)
    # Sharpness may use nearby visible skin outside the reference contour, but
    # never all positive logits in the crop (which can include another face).
    support = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))).astype(bool) & real
    projection = mask.astype(bool)
    source_points = display_points @ affine[:, :2].T + affine[:, 2]
    region = Region(projection & real, total, support, method, outline=outline.tolist(), landmarks=source_points,
                    association=rule, presence_fit=fit)
    if pending:
        raise MeshNeedsConfirmation(region, projection, anchors)
    if rule:
        return region
    if standalone:
        try:
            region.association = associate(item.face, anchors, expected, near_eye, outline, method)
            return region
        except VisibilityGeometryError:
            if candidate is None:
                raise
    return candidate.confirm(region, projection, anchors, expected, contour_box_iou(item.face.box, outline))


class Mesh:
    """MediaPipe session and on-demand profile regressor owned by the visibility worker."""
    def __init__(self, config, paths):
        from .models import ASSETS, ensure_assets, verified_bytes
        from .runtime import runtime, session
        from .expression_onnx import check_io
        from .portrait_threads import native_threads
        self.config, self.paths = config, paths
        self.profile_model = None
        if 'expression_mesh' not in paths:
            paths = ensure_assets(config, keys=['expression_mesh'])
        blob = verified_bytes(paths['expression_mesh'], ASSETS['expression_mesh'])
        self.session, self.device = session(config, blob, runtime_info=runtime(config),
                                           cpu_fallback=False, cpu_threads=native_threads(config))
        check_io(self.session, 'input_12', (None, 256, 256, 3),
                 {'Identity': (None, 1, 1, 1434), 'Identity_1': (None, 1, 1, 1), 'Identity_2': (None, 1)})

    def region(self, item):
        # Same upright pixels, different normalization/layout; no second crop.
        blob = item[0][0].transpose(1, 2, 0)
        rgb = blob*np.array([.229, .224, .225], np.float32)+np.array([.485, .456, .406], np.float32)
        values, presence = self.session.run(['Identity', 'Identity_1'],
                                            {'input_12': np.ascontiguousarray(rgb[None])})
        if values.shape != (1, 1, 1, 1434) or presence.shape != (1, 1, 1, 1):
            raise ValueError('Face contour model returned incompatible outputs.')
        try:
            return mesh_region(values, float(presence.ravel()[0]), item)
        except VisibilityGeometryError as primary:
            if getattr(item, 'profile_input', None) is None:
                raise
            candidate = primary if isinstance(primary, MeshNeedsConfirmation) else None
            if candidate is None and not profile_direction(expected_anchors(item)):
                blocker = primary.diagnostics.get('mesh_comparison_blocker')
                reason = blocker or 'no eligible MediaPipe contour'
                primary.diagnostics['mesh_recovery_skip'] = f'3DDFA-V2 skipped (no detector profile, {reason}).'
                raise
            from .profile_mesh import ProfileMesh
            if self.profile_model is None:
                self.profile_model = ProfileMesh(self.config, self.paths)
            try:
                if candidate is not None:
                    region = self.profile_model.region(item, candidate=candidate)
                else:
                    region = self.profile_model.region(item)
            except VisibilityGeometryError as secondary:
                secondary.diagnostics['mesh_primary_error'] = str(primary)
                secondary.diagnostics['mesh_recovery_model'] = '3ddfa_v2'
                secondary.diagnostics.update({k:v for k,v in primary.diagnostics.items()
                                              if k != 'visibility_geometry_error'})
                raise
            if region.method == '3ddfa_v2':
                region.reason = str(primary)
            return region

    def close(self):
        self.session = self.profile_model = None


def resolve(model, item):
    mesh = getattr(model, 'mesh', None)
    mode = getattr(model, 'region_requested', 'mesh' if mesh is not None else 'ellipse')
    if mode in ('mesh', 'mesh_3ddfa_fallback'):
        if mesh is None:
            raise VisibilityError('Mesh visibility model is unavailable; ellipse fallback is disabled.')
        if not hasattr(item, 'face'):
            raise VisibilityGeometryError('Mesh visibility requires prepared face geometry; no ellipse fallback.')
        if getattr(item, 'region_mode', None) != mode:
            raise VisibilityGeometryError('Mesh visibility requires its box-based crop, not an ellipse input.')
        region = mesh.region(item)
    else:
        if item[1] is None or not item[2]:
            raise VisibilityGeometryError('Ellipse visibility requires an explicitly prepared ellipse.')
        region = Region(item[1], item[2], item[1], 'ellipse')
    if region.comparison is not None and region.comparison['source_fraction'] < model.minimum_source_fraction:
        error = VisibilityGeometryError('Insufficient real-source coverage for the two face contours.')
        error.diagnostics['mesh_surface_comparison'] = region.comparison
        raise error
    count = int(region.mask.sum())
    if not count or count/region.total < model.minimum_source_fraction:
        raise VisibilityGeometryError('Insufficient face region coverage in the real source.',
                                      source_pixels=count, face_pixels=region.total)
    return region

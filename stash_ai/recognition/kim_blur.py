"""Subject-local inference on natural RGB. Apply the mask only to the output."""
import math

import numpy as np

from .kim_policy import CHANNELS, METHOD
from .models import Asset
from .profiling import pipeline_stage

WEIGHTS = Asset('HyeongseokSon1/deep_blur_detection_and_classification',
                '0c21f4ec96cf0d26d5e803a2ed23eb732327da05', 'final_model.ckpt.data-00000-of-00001',
                '7953be685623993b3325c3a78a43ea3e27e87ffc8f41c5957432462008f24689',
                134014512, 'AGPL-3.0')
URL = ('https://drive.usercontent.google.com/download?'
       'id=11FBVmAIfeHDHpOjLXewzpA2lgcOOqo2_&export=download&confirm=t')
MAX_SIDE = 256


class Estimator:
    """Lazy model shared by the face and body backends of one invocation."""
    def __init__(self, config):
        self.config = config
        self.model = None

    def close(self):
        self.model = None

    @pipeline_stage('kim_model_load')
    def _load(self):
        from . import kim_network
        from .models import verified_bytes
        from .sapiensid_inference import resolve_device
        path = self.config.model_dir / 'kim_blur' / WEIGHTS.filename
        if not path.is_file():
            if not self.config.data['models']['download_missing']:
                raise FileNotFoundError(f'Missing Kim blur checkpoint {path}. Model downloads are disabled.')
            from .sapiensid_downloads import install
            install(URL, path, WEIGHTS.size, WEIGHTS.sha256, label='Kim blur')
        self.device = resolve_device(self.config.data['models']['device'])
        self.model = kim_network.load(verified_bytes(path, WEIGHTS), self.device)

    def measure(self, rgb, mask, region):
        return self.measure_many([prepare(rgb, mask, region)])[0]

    @pipeline_stage('kim_blur')
    def measure_many(self, requests):
        from .inference_cache import many
        result = list(requests)
        pending = [i for i, item in enumerate(requests) if not isinstance(item, dict)]
        from .profiling import pipeline_count
        for item in requests:
            if isinstance(item, dict) and item.get('status') in ('empty_region','mask_unavailable'):
                pipeline_count('kim_'+item['status'])
        if not pending:
            return result
        device = self.config.data['models']['device'] if self.config else str(self.device)
        if device == 'auto':
            from .sapiensid_inference import resolve_device
            device = str(resolve_device(device))
        # The input includes the exact padded pixels and resized mask. Neither
        # the admission thresholds nor the observation UUID affect this score.
        try:
            measured = many('kim_measurement', [METHOD, WEIGHTS.sha256, device],
                            [requests[i] for i in pending], self._calculate)
        except Exception:
            pipeline_count('kim_estimator_exception')
            raise
        for i, record in zip(pending, measured, strict=True):
            result[i] = record
        return result

    def _calculate(self, requests):
        import torch
        if self.model is None:
            self._load()
        groups = {}
        for i, item in enumerate(requests):
            groups.setdefault(item[0].shape, []).append(i)
        result = [None] * len(requests)
        step = self.config.data['execution'].get('kim_batch_size', 1) if self.config else 8
        for (height, width, _), indices in groups.items():
            limit = step
            if torch.device(self.device).type == 'cuda':
                free, _ = torch.cuda.mem_get_info(self.device)
                # Conservative activation estimate, leaving room for other backends.
                limit = min(step, max(1, free // (4 * height * width * 4096)))
            while indices:
                chunk = indices[:limit]
                try:
                    output = self._infer([requests[i][0] for i in chunk])
                except torch.cuda.OutOfMemoryError:
                    if len(chunk) == 1:
                        raise
                    limit = len(chunk) // 2
                    continue
                for i, maps in zip(chunk, output, strict=True):
                    result[i] = reduce_maps(maps, *requests[i][1:])
                del output, indices[:len(chunk)]
        return result

    def _infer(self, pixels):
        import torch
        with torch.inference_mode():
            x = torch.from_numpy(np.stack(pixels)).permute(0, 3, 1, 2)
            x = x.to(device=self.device, dtype=torch.float32, memory_format=torch.channels_last)
            return self.model(x).cpu().numpy()


def prepare(rgb, mask, region):
    import cv2
    h, w = rgb.shape[:2]
    scale = min(1., MAX_SIDE / max(w, h))
    size = max(1, round(w * scale)), max(1, round(h * scale))
    if mask is None:
        weights = np.ones(size[::-1], np.float32)
    else:
        if mask.shape != (h, w):
            raise ValueError('Kim blur mask must match the source crop.')
        weights = cv2.resize(mask.astype(np.float32), size, interpolation=cv2.INTER_AREA)
    area = weights.sum(dtype=np.float64)
    if not area:
        return unavailable('empty_region', region)
    if size != (w, h):
        rgb = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
    w, h = size
    extra_y, extra_x = (-h) % 16, (-w) % 16
    top, left = extra_y // 2, extra_x // 2
    padded = cv2.copyMakeBorder(rgb, top, extra_y-top, left, extra_x-left, cv2.BORDER_REPLICATE)
    return padded, weights, region, top, left


def reduce_maps(maps, weights, region, top, left):
    h, w = weights.shape
    size = (w, h)
    area = weights.sum(dtype=np.float64)
    prob = maps[:, top:top+h, left:left+w]
    if not np.isfinite(prob).all():
        return unavailable('invalid_probabilities', region)
    weighted = prob * weights
    scores = (weighted.sum(axis=(1, 2), dtype=np.float64) / area).clip(0, 1)
    from .kim_preview import pack
    return dict(method=METHOD, status='measured', region=region, size=list(size),
                **dict(zip(CHANNELS, map(float, scores), strict=True)),
                blur=min(1., float(scores[1]+scores[2])), preview=pack(weighted, weights))


class _Prepare:
    measure = staticmethod(prepare)


def grouped(estimator, subjects, crop):
    if not isinstance(estimator, Estimator):
        return [crop(estimator, subject) for subject in subjects]
    pending = []
    results = []
    step = estimator.config.data['execution'].get('kim_batch_size', 1) if estimator.config else 8
    for subject in subjects:
        pending.append(crop(_Prepare, subject))
        if len(pending) >= step:
            results.extend(estimator.measure_many(pending))
            pending.clear()
    if pending:
        results.extend(estimator.measure_many(pending))
    return results


def unavailable(reason, region=None):
    return dict(method=METHOD, status=reason, region=region)


def face(model, image, detection, support, *, masked):
    import cv2
    from .sharpness_preview import unpack_mask
    if model is None:
        return unavailable('model_unavailable')
    x, y, w, h = detection.box
    cx, cy = x+w/2, y+h/2
    half = .7 * max(w, h)
    left, top = max(0, int(cx-half)), max(0, int(cy-half))
    right, bottom = min(image.width, math.ceil(cx+half)), min(image.height, math.ceil(cy+half))
    if w <= 0 or h <= 0 or right <= left or bottom <= top:
        return unavailable('empty_region')
    if masked:
        region = 'faceocc_mask'
        if not support or not support.get('support'):
            return unavailable('mask_unavailable', region)
        aligned = unpack_mask(support['support'], (112, 112)).astype(np.uint8)
        matrix = np.array(support['matrix'], dtype=np.float64)
        matrix[:, 2] += matrix[:, :2] @ (left, top)
        mask = cv2.warpAffine(aligned, matrix, (right-left, bottom-top),
                              flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
    else:
        region = 'face_ellipse'
        from .face_region import ellipse
        from .visibility import VisibilityGeometryError
        try:
            (cx, cy), (cosine, sine), (rx, ry) = ellipse(detection)
        except VisibilityGeometryError:
            return unavailable('invalid_landmarks', region)
        yy, xx = np.ogrid[top:bottom, left:right]
        dx, dy = xx + .5 - cx, yy + .5 - cy
        mask = ((dx*cosine + dy*sine)/rx)**2 + ((dy*cosine - dx*sine)/ry)**2 <= 1
    with image.crop((left, top, right, bottom)) as crop, crop.convert('RGB') as rgb:
        return model.measure(np.asarray(rgb), mask, region)


def assess_face(backend, image, detection, quality, settings, support, *, masked):
    from .kim_policy import failure
    record = face(getattr(backend, 'kim_blur', None), image, detection, support, masked=masked)
    quality['kim_blur'] = record
    failed = failure(record, settings)
    return 'face_' + failed if failed else None


def body(model, image, person, foreground, *, masked):
    if model is None:
        return unavailable('model_unavailable')
    if masked and foreground is None:
        return unavailable('mask_unavailable', 'sam_mask')
    with image.crop(person['bounds']) as crop, crop.convert('RGB') as rgb:
        return model.measure(np.asarray(rgb), foreground[0] if masked else None,
                             'sam_mask' if masked else 'person_crop')

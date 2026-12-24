"""Optional Sapiens2 part evidence. Regions are soft evidence, never cut lines."""
import hashlib
import numpy as np

from .refinement_budget import budget

REVISION = '449b3c5335e6722bb94990abdd1aa6e612432f22'
BASE = 'https://huggingface.co/facebook/sapiens2-seg-0.4b/resolve/' + REVISION + '/'
FILES = {
    'config.json': (3917, 'b7db51e87e88e28551037adce77223a54a207c0a1c3a8f309ef920b4aeb2f703'),
    'preprocessor_config.json': (476, 'c63123e8d940368bb27f2011cfb45e23f5add5d0a73c10b717f114b2ec1dc858'),
    'model.safetensors': (1626451404, 'b85fdb50b7d6123a967d5ee4a505e222baff8d2f7ad6bbf353578c1a61dfbac9'),
}


def assets(config):
    from .sapiensid_assets import _require_download
    from .sapiensid_downloads import install
    directory = config.model_dir / 'sapiens2_seg' / REVISION
    for name, (size, digest) in FILES.items():
        path = directory / name
        if not path.exists():
            _require_download(config, path)
            install(BASE + name, path, size, digest, label='Sapiens2 parts')
        with path.open('rb') as stream:
            if path.stat().st_size != size or hashlib.file_digest(stream, 'sha256').hexdigest() != digest:
                raise ValueError(f'Invalid Sapiens2 segmentation asset {name}')
    return directory


class Parts:
    def __init__(self, config, device):
        import torch
        from transformers import Sapiens2ForSemanticSegmentation, Sapiens2ImageProcessor
        root = assets(config)
        self.processor = Sapiens2ImageProcessor.from_pretrained(root, local_files_only=True)
        self.dtype = torch.float16 if str(device).startswith('cuda') else torch.bfloat16
        self.model = Sapiens2ForSemanticSegmentation.from_pretrained(
            root, local_files_only=True, use_safetensors=True, dtype=self.dtype,
            attn_implementation='sdpa').to(device).eval()
        self.device = device

    def resident_modules(self):
        return [self.model]

    def predict(self, image):
        import torch
        with torch.inference_mode():
            tensor = self.processor(images=image, return_tensors='pt',
                                    size={'height': 512, 'width': 384}).pixel_values
            logits = self.model(pixel_values=tensor.to(self.device, self.dtype)).logits.float()
            # Bound temporary 29-channel logits even with high-resolution source media.
            scale = min(1., 768 / max(image.size))
            size = tuple(max(1, round(d * scale)) for d in image.size[::-1])
            labels = torch.nn.functional.interpolate(logits, size=size, mode='bilinear', align_corners=False)
            return labels[0].argmax(dim=0).to(torch.uint8).cpu().numpy()


def labels(state):
    from .resident_models import current, Stage
    state = getattr(state, 'contact_source', state)
    if not hasattr(state, 'part_labels'):
        state.part_labels = None
        if budget(state.image, state.settings).admit('rf_contact_parts'):
            w = state.workflow
            from . import contact_cache
            from .profiling import pipeline_timing

            def compute():
                if w.contact_parts is None:
                    config, device = w.config, w.device
                    def load():
                        with pipeline_timing('contact_parts_load'):
                            return Parts(config, device)
                    key = ('rf_contact_parts', str(config.model_dir), REVISION, str(device))
                    w.contact_parts = Stage(key, load, device) if current() is not None else load()
                from .contact_profile import forward
                with forward('parts', getattr(w, 'device', None)):
                    return w.contact_parts.predict(state.image)

            if contact_cache.cacheable(state.image):
                contract = ('parts-v1', REVISION, str(w.device), 512, 384, 768)
                state.part_labels = contact_cache.one('parts', contract, state.image, compute)
            else:
                state.part_labels = compute()
    return state.part_labels


FEET = (5, 9, 10, 14, 18, 19)
FACES = (3,)


def _components(mask, parts, classes, fraction):
    import cv2
    small = cv2.resize(mask.astype(np.uint8), parts.shape[::-1], interpolation=cv2.INTER_NEAREST)
    area = int(small.sum())
    width = max(3, int(np.sqrt(area) * .016) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (width, width))
    bits = small & np.isin(parts, classes)
    closed = cv2.morphologyEx(bits, cv2.MORPH_CLOSE, kernel)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(closed)
    return bits, labels, [(j, row[:4]) for j, row in enumerate(stats[1:], 1)
                          if row[4] >= max(24, fraction * area)]


def regions(mask, parts):
    return dict(feet=len(_components(mask, parts, FEET, .002)[2]),
                heads=len(_components(mask, parts, FACES, .004)[2]))


def penalty(mask, parts):
    if parts is None:
        return 0
    values = regions(mask, parts)
    return max(0, values['feet'] - 2) + max(0, values['heads'] - 1)


def _centers(mask, parts, classes, fraction):
    """Use the thickest original pixel, never the centroid of a concave or closed region."""
    import cv2
    bits, labels, regions = _components(mask, parts, classes, fraction)
    result = []
    for j, (x, y, w, h) in regions:
        roi = np.s_[y:y+h, x:x+w]
        component = bits[roi] & (labels[roi] == j)
        depth = cv2.distanceTransform(np.pad(component, 1), cv2.DIST_L2, 3)[1:-1, 1:-1]
        dy, dx = np.unravel_index(depth.argmax(), depth.shape)
        result.append((x+dx, y+dy))
    return np.asarray(result, np.float32).reshape(-1, 2) * np.asarray(mask.shape[::-1]) / parts.shape[::-1]


def prompts(mask, parts, xy, valid, distance):
    """Match both ankles or an observed head before assigning any surplus region."""
    from .mask_cleanup import inside
    result = []

    def extra(points, anchors):
        gaps = np.linalg.norm(anchors[:, None] - points, axis=-1)
        nearest = np.argmin(gaps, axis=1)
        if len(set(nearest)) != len(anchors) or gaps.min(axis=1).max() > 2.5*distance:
            return
        for j, point in enumerate(points):
            if (j not in nearest and gaps[:, j].min() > 2*distance
                    and np.linalg.norm(xy[valid] - point, axis=1).min() > distance):
                result.append(point)

    if valid[15:17].all():
        feet = _centers(mask, parts, FEET, .002)
        if 3 <= len(feet) <= 4:
            extra(feet, xy[15:17])
    if valid[:5].any():
        faces = _centers(mask, parts, FACES, .004)
        if len(faces) == 2:
            extra(faces, np.median(xy[:5][valid[:5]], axis=0, keepdims=True))
    points = np.asarray(result, np.float32).reshape(-1, 2)
    return points[inside(mask, points)]

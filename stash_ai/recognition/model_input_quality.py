"""Sharpness in encoder coordinates, with conservative resampled mask support."""
from functools import lru_cache
import numpy as np

from .encoder_resize import BodyResize, warp_face
from .blur_quality import batch, records
from .sharpness_policy import INPUT_SPACE as SPACE


class FaceInput(tuple):
    """The projected-mask coordinates plus the recipe for inspector replay."""
    def __new__(cls, coords, preview):
        item = super().__new__(cls, coords)
        item.preview = preview
        return item

    def __getnewargs__(self):
        return tuple(self), self.preview


def face_input(image, face, affine, pixels=None, method='bilinear'):
    """Keep exact encoder pixels and map their centers into the FaceOcc mask.

    OpenCV uses integer pixel centers; PIL affine sampling uses half centers.
    The mapping is geometric, never a resize of the already resampled 256px RGB.
    """
    import cv2
    from .aura import similarity_matrix
    try:
        matrix = similarity_matrix(face.landmarks)
    except ValueError as error:
        from .visibility import VisibilityGeometryError
        raise VisibilityGeometryError('Cannot align recognition sharpness input: '+str(error)) from error
    from .sharpness_preview import LUMA, face_recipe
    supplied = pixels is not None
    if pixels is None:
        with image.convert('RGB') as rgb:
            pixels = warp_face(np.asarray(rgb), matrix, method)
    gray = np.asarray(pixels, np.float32) @ LUMA
    if gray.shape != (112, 112):
        raise ValueError('Face sharpness requires the recognizer 112x112 RGB input.')
    y, x = np.indices((112, 112), dtype=np.float32)
    source = cv2.invertAffineTransform(matrix)
    sx = source[0, 0]*x + source[0, 1]*y + source[0, 2]
    sy = source[1, 0]*x + source[1, 1]*y + source[1, 2]
    real = (sx >= 0) & (sy >= 0) & (sx <= image.width-1) & (sy <= image.height-1)
    if method != 'bilinear':
        # Exclude encoder samples that blend real pixels with the black warp border.
        radius = {'bicubic': 2, 'spline36': 3, 'lanczos4': 4}[method]
        for coord, length in ((sx, image.width), (sy, image.height)):
            base = np.floor(coord)
            real &= (coord == base) | ((base >= radius-1) & (base+radius < length))
    inverse = cv2.invertAffineTransform(np.asarray(affine, np.float64).reshape(2, 3))
    mx = inverse[0, 0]*(sx+.5) + inverse[0, 1]*(sy+.5) + inverse[0, 2] - .5
    my = inverse[1, 0]*(sx+.5) + inverse[1, 1]*(sy+.5) + inverse[1, 2] - .5
    coords = gray, real, mx.astype(np.float32), my.astype(np.float32)
    from .regional_sharpness import face_layout
    from . import face_texture
    recipe = face_recipe(matrix, method, gray, image, supplied)
    recipe['regional_layout'] = face_layout(face)
    recipe['texture_layout'] = face_texture.layout(recipe['regional_layout']['kind'], face.landmarks, matrix)
    if method == 'bilinear':
        return FaceInput(coords, recipe)
    # Map the source kernel's full square footprint to the mask lattice.
    reach = np.ceil(radius * np.abs(inverse[:, :2]).sum(axis=1)).astype(int)
    return FaceInput((*coords, tuple(reach)), recipe)


def project_masks(masks, inputs, xp=np):
    """Require every bilinear mask tap, including holes, to be foreground."""
    def array(value):
        return np.asarray(value) if xp is np else xp.as_tensor(value, device=masks.device)
    x, y = (array(np.stack([item[i] for item in inputs])) for i in (2, 3))
    left = xp.floor(x).astype(np.int64) if xp is np else xp.floor(x).long()
    top = xp.floor(y).astype(np.int64) if xp is np else xp.floor(y).long()
    n, height, width = masks.shape
    if any(len(item) > 4 for item in inputs):
        # Erode each native mask before applying the usual bilinear projection.
        filtered = []
        for mask, item in zip(masks, inputs):
            if len(item) == 4:
                filtered.append(mask)
                continue
            rx, ry = item[4]
            if 2*rx >= width or 2*ry >= height:
                filtered.append(xp.zeros_like(mask))
            elif xp is np:
                import cv2
                kernel = np.ones((2*ry+1, 2*rx+1), np.uint8)
                filtered.append(cv2.erode(mask.astype(np.uint8), kernel,
                    borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool))
            else:
                from torch.nn import functional as F
                invalid = F.pad((~mask)[None,None].float(), (rx,rx,ry,ry), value=1.)
                filtered.append(F.max_pool2d(invalid, (2*ry+1,2*rx+1), stride=1)[0,0] == 0)
        masks = xp.stack(filtered)
    index = np.arange(n)[:, None, None] if xp is np else xp.arange(n, device=masks.device)[:, None, None]
    valid = array(np.stack([item[1] for item in inputs]))
    for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1)):
        xx, yy = left+dx, top+dy
        needed = ((x-left > 1e-6) if dx else (x-left < 1-1e-6)) & ((y-top > 1e-6) if dy else (y-top < 1-1e-6))
        inside = (xx >= 0) & (xx < width) & (yy >= 0) & (yy < height)
        valid = valid & (~needed | (inside & masks[index, yy.clip(0, height-1), xx.clip(0, width-1)]))
    return valid


def faces(inputs, masks, *, diagnostics=True, xp=np):
    pixels = np.stack([item[0] for item in inputs])
    if xp is not np:
        pixels = xp.as_tensor(pixels, device=masks.device)
    projected = project_masks(masks, inputs, xp)
    summaries = batch(pixels, projected, xp)
    summaries = summaries if xp is np else summaries.cpu().tolist()
    from .face_edge_retry import retain_retries
    quality = records(summaries, diagnostics=diagnostics)
    from .sharpness_preview import pack_mask
    if xp is np:
        masks_cpu = projected
    elif projected.device.type == 'cpu':
        masks_cpu = projected.numpy()
    else:
        # Only packed mask bits cross the device boundary. Reuse for retry.
        parts = projected.reshape(len(inputs), 112, 14, 8)
        weights = xp.tensor([128 >> i for i in range(8)], dtype=xp.uint8, device=parts.device)
        packed = (parts*weights).sum(dim=-1).to(xp.uint8).cpu().numpy()
        masks_cpu = np.unpackbits(packed, axis=-1).astype(bool)
    from . import face_texture, regional_sharpness
    retain_retries(quality, inputs, masks_cpu)
    for value, item, mask in zip(quality, inputs, masks_cpu, strict=True):
        recipe = getattr(item, 'preview', {})
        layout = recipe.get('regional_layout', {'kind': 'unavailable'})
        value.update(regional_sharpness.measure(item[0], mask, layout))
        value.update(face_texture.measure(item[0], mask, recipe.get('texture_layout', {'kind': 'unavailable'})))
        if hasattr(item, 'preview'):
            value['sharpness_preview'] = dict(item.preview, support=pack_mask(mask & np.isfinite(item[0])))
    return [dict(value, sharpness_space=SPACE, sharpness_input_size=[112, 112]) for value in quality]


def body_input(image, mask, encoder_mask, resize, prepare):
    """Use the same square padding and resampling as SapiensID."""
    import torch
    from PIL import Image
    from .sapiensid_v1 import square_resize
    with image.convert('RGB') as rgb:
        source = np.asarray(rgb).copy()
    support = np.ones(source.shape[:2], bool) if mask is None else np.asarray(mask, bool).copy()
    if encoder_mask is not None:
        encoder_mask = np.asarray(encoder_mask, bool)
        source[~encoder_mask] = 127
        # Do not count the synthetic outline even when mask-based measurement
        # is disabled; retain both constant background and foreground interiors.
        import cv2
        kernel = np.ones((3, 3), 'uint8')
        homogeneous = (cv2.erode(encoder_mask.astype('uint8'), kernel)
                       | cv2.erode((~encoder_mask).astype('uint8'), kernel))
        support &= homogeneous.astype(bool)
    with Image.fromarray(source) as pixels:
        prepared = prepare(pixels, resize)[0]
    from .sharpness_preview import body_luminance
    gray = body_luminance(prepared)
    valid = square_resize(torch.from_numpy(support.astype(np.float32))[None], fill=0, resize=resize, support=True)[0] >= 1-1e-6
    return gray, valid


def body_edge_luminance(image, resize, gray, masked_input):
    if not masked_input:
        return gray
    from .sapiensid_v1 import preprocess
    from .sharpness_preview import body_luminance
    return body_luminance(preprocess(image, resize)[0]).numpy()


@lru_cache(maxsize=8)
def _real_footprint(height, width, resize):
    """Only real-vs-padding support is independent of foreground pixels."""
    import torch
    from .sapiensid_v1 import square_resize
    ones = torch.ones((1, height, width), dtype=torch.float32, device='cpu')
    valid = square_resize(ones, fill=0, resize=resize, support=True)[0].numpy() >= 1-1e-6
    valid.flags.writeable = False
    return valid


def _body_edges(image, mask, encoder_mask, resize, pixels, support, recipe):
    import torch
    from .body_edge_width import empty, measure
    from .sapiensid_v1 import square_resize
    from .sharpness_gates import BODY_EDGE_METHOD
    from .sharpness_preview import edge_recipe
    if mask is None:
        return dict(method=BODY_EDGE_METHOD, interior=empty('mask_unavailable'), outline=empty('mask_unavailable'))
    source_mask = torch.from_numpy(np.array(mask, dtype=np.float32))[None]
    silhouette = square_resize(source_mask, fill=0, resize=resize)[0].numpy() >= .5
    footprint = _real_footprint(*source_mask.shape[1:], resize)
    raw = body_edge_luminance(image, resize, pixels, encoder_mask is not None)
    evidence, marks = measure(raw, support, footprint, silhouette)
    recipe['body_edges'] = edge_recipe(raw, marks)
    return evidence


def body(image, mask=None, encoder_mask=None, resize=BodyResize(), *, points=None):
    """Measure body pixels. The historical points argument is accepted for callers of the Regional API."""
    import torch
    from .sapiensid_v1 import quality_input
    from .sharpness_preview import body_recipe
    from .profiling import pipeline_timing
    from .body_quality_cache import parts

    prepared = None
    def inputs():
        nonlocal prepared
        if prepared is None:
            with pipeline_timing('body_quality_prepare'):
                prepared = body_input(image, mask, encoder_mask, resize, quality_input)
        return prepared

    def blur():
        gray, valid = inputs()
        with pipeline_timing('body_quality_detail'):
            return records(batch(gray[None], valid[None], torch).tolist(), diagnostics=True)[0]

    def edges():
        gray, valid = inputs()
        with pipeline_timing('body_quality_edges'):
            pixels, support = gray.numpy(), valid.numpy()
            preview = body_recipe(pixels, support, mask is not None, encoder_mask is not None, resize)
            evidence = _body_edges(image, mask, encoder_mask, resize, pixels, support, preview)
            return evidence, preview

    value, (evidence, preview) = parts(image, mask, encoder_mask, resize, blur, edges)
    return dict(value, sharpness_preview=preview, body_edge_width=evidence,
                sharpness_space=SPACE, sharpness_input_size=[384, 384],
                sharpness_source_size=list(image.size), sharpness_scale=384/resize.square_side(*image.size))

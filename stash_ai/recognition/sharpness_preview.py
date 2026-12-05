"""Reproduce the measured luminance and retained support from a verified VTT cue."""
from base64 import b64decode, b64encode
import hashlib
from io import BytesIO
import zlib

import numpy as np
from PIL import Image

from .encoder_resize import BodyResize, FACE_FILTERS, UPSCALE, DOWNSCALE, warp_face

LUMA = np.array([.299, .587, .114], np.float32)


def display_pixels(gray):
    return np.rint(np.clip(gray, 0, 255)).astype(np.uint8)


def _encode(data):
    return b64encode(zlib.compress(data, level=1)).decode('ascii')


def _decode(encoded, size):
    if not isinstance(encoded, str) or len(encoded) > 2*(size+32):
        raise ValueError('Invalid sharpness preview data.')
    reader = zlib.decompressobj()
    raw = reader.decompress(b64decode(encoded, validate=True), size+1)
    if len(raw) != size or not reader.eof or reader.unused_data:
        raise ValueError('Incomplete sharpness preview data.')
    return np.frombuffer(raw, np.uint8)


def pack_mask(mask):
    return _encode(np.packbits(mask).tobytes())


def unpack_mask(encoded, shape):
    n = int(np.prod(shape))
    return np.unpackbits(_decode(encoded, (n+7)//8), count=n).reshape(shape).astype(bool)


def face_recipe(matrix, method, gray, source, supplied):
    pixels = display_pixels(gray)
    record = dict(matrix=matrix.tolist(), filter=method, digest=hashlib.sha256(pixels).hexdigest())
    if supplied:
        # Some recognizers use a different alignCrop implementation or invert
        # input normalization. Preserve any display-level difference losslessly.
        with source.convert('RGB') as rgb:
            expected = display_pixels(warp_face(np.asarray(rgb), matrix, method).astype(np.float32) @ LUMA)
        delta = pixels ^ expected
        if delta.any():
            record['delta'] = _encode(delta.tobytes())
    return record


def body_luminance(prepared):
    return (((prepared+1)*127.5) * prepared.new_tensor(LUMA)[:, None, None]).sum(dim=0)


def body_recipe(gray, valid, encoder_mask, resize):
    record = dict(digest=hashlib.sha256(display_pixels(gray)).hexdigest(), support=pack_mask(valid),
                  resize=[resize.upscale, resize.downscale])
    if encoder_mask is not None:
        record['encoder_mask'] = pack_mask(encoder_mask)
    return record


def _layers(pixels, mask, retry):
    from .blur_quality import _interior, RADIUS
    from .face_edge_retry import EDGE_COLORS
    inner = np.zeros_like(mask)
    inner[RADIUS:-RADIUS, RADIUS:-RADIUS] = _interior(mask[None].astype(np.int32))[0]
    tinted = np.repeat(pixels[:, :, None], 3, axis=2)
    tinted[~mask] //= 4
    # Amber distinguishes valid source pixels from valid *centers*.
    rim = mask & ~inner
    tinted[rim] = (tinted[rim].astype(np.uint16) + [255, 170, 0]) // 2
    result = [('Encoder luminance · 1:1', Image.fromarray(pixels)),
              ('Primary · eligible centers in grayscale, footprint margin in amber, excluded region dimmed', Image.fromarray(tinted))]
    if isinstance(retry, dict) and isinstance(retry.get('preview_png'), str):
        encoded = retry['preview_png']
        if len(encoded) > 32768:
            raise ValueError('Invalid retry edge map.')
        with Image.open(BytesIO(b64decode(encoded, validate=True)), formats=['PNG']) as image:
            if image.size != (112,112) or image.mode != 'P':
                raise ValueError('Invalid retry edge map.')
            indices = np.asarray(image)
        overlay = np.repeat(pixels[:, :, None], 3, axis=2)
        overlay[indices == 0] //= 4
        for index, color in enumerate(EDGE_COLORS, 2):
            overlay[indices == index] = list(bytes.fromhex(color[1:]))
        result.append(('Retry · accepted edge centers at 0°, 90°, 45°, 135° in red, blue, yellow, green', Image.fromarray(overlay)))
    return result


def reconstruct(source, kind, record, retry=None):
    if kind == 'face':
        matrix = np.asarray(record['matrix'], np.float64)
        method = record['filter']
        if matrix.shape != (2,3) or not np.isfinite(matrix).all() or method not in FACE_FILTERS:
            raise ValueError('Invalid recorded face alignment.')
        rgb = warp_face(np.asarray(source), matrix, method)
        pixels = display_pixels(rgb.astype(np.float32) @ LUMA)
        if 'delta' in record:
            pixels ^= _decode(record['delta'], pixels.size).reshape(pixels.shape)
    else:
        from .sapiensid_v1 import preprocess
        up, down = record['resize']
        if up not in UPSCALE or down not in DOWNSCALE:
            raise ValueError('Invalid recorded body resize.')
        if 'encoder_mask' in record:
            owned = unpack_mask(record['encoder_mask'], (source.height, source.width))
            rgb = np.asarray(source).copy()
            rgb[~owned] = 127
            source = Image.fromarray(rgb)
        pixels = display_pixels(body_luminance(preprocess(source, BodyResize(up, down))[0]).numpy())
    if hashlib.sha256(pixels).hexdigest() != record['digest']:
        raise ValueError('Replayed luminance differs from the measured input.')
    return _layers(pixels, unpack_mask(record['support'], pixels.shape), retry)


def load(previews, row, scope, quality):
    kind = row['kind']
    face = kind == 'face'
    evidence = {} if face else None
    frame, caption = previews.image(kind, row['id'], scope, (None, 'Sharpness input'),
                                    full=face, face_evidence=evidence)
    if frame is None:
        return [], caption
    with frame:
        images = reconstruct(frame, kind, quality['sharpness_preview'], quality.get('face_edge_retry'))
        if face:
            x, y, w, h = evidence['geometry'][:4]
            bounds = (max(0, int(x)), max(0, int(y)), min(frame.width, int(np.ceil(x+w))),
                      min(frame.height, int(np.ceil(y+h))))
            crop = frame.crop(bounds)
        else:
            crop = frame.copy()
        dimensions = crop.size
        crop.thumbnail((384, 384))
        images.insert(0, (f"Source {'face box' if face else 'person crop'} · {dimensions[0]}×{dimensions[1]} px", crop))
        return images, caption

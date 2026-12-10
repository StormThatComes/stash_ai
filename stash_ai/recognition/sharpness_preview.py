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


def body_recipe(gray, valid, masked_region, masked_input, resize):
    return dict(digest=hashlib.sha256(display_pixels(gray)).hexdigest(),
                support_digest=hashlib.sha256(np.packbits(valid)).hexdigest(),
                masked_region=masked_region, masked_input=masked_input,
                resize=[resize.upscale, resize.downscale])


def edge_recipe(raw, marks):
    return dict(raw_digest=hashlib.sha256(display_pixels(raw)).hexdigest(),
                interior=_encode(marks[0].tobytes()), outline=_encode(marks[1].tobytes()))


def _edge_layers(raw, record):
    from PIL import ImageDraw
    from .face_edge_retry import EDGE_COLORS
    from .split_blur import DIRECTIONS
    pixels = display_pixels(raw)
    if hashlib.sha256(pixels).hexdigest() != record['raw_digest']:
        raise ValueError('Replayed source luminance differs from the body edge measurement.')
    result = []
    for key, title in (('interior', 'Interior'), ('outline', 'Outline (diagnostic only)')):
        marks = _decode(record[key], pixels.size).reshape(pixels.shape)
        overlay = Image.fromarray(pixels).convert('RGB')
        draw = ImageDraw.Draw(overlay)
        for y, x in zip(*np.nonzero(marks), strict=True):
            direction, quarters = divmod(int(marks[y, x]), 64)
            dy, dx = DIRECTIONS[direction]
            half = quarters/(8*np.hypot(dx, dy))
            draw.line((round(x-half*dx), round(y-half*dy), round(x+half*dx), round(y+half*dy)),
                      fill=EDGE_COLORS[direction])
        label = f'{title} · measured centers and 10–90% widths · 0° red, 90° blue, 45° yellow, 135° green'
        result.append((label, overlay))
    return result


def _layers(pixels, mask, retry, regional=None, texture=None):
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
    if texture and texture.get('kind') in ('frontal', 'profile'):
        from .face_texture import centers
        names, _, sampled = centers(texture, mask)
        palette = {'image_left_eye': ('cyan', (0, 190, 255)), 'eye': ('cyan', (0, 190, 255)),
                   'image_right_eye': ('amber', (255, 170, 0)), 'nose': ('green', (110, 230, 120)),
                   'mouth': ('pink', (255, 110, 180))}
        overlay = np.repeat((pixels//4)[:, :, None], 3, axis=2)
        for index, name in enumerate(names, 1):
            overlay[sampled == index] = palette[name][1]
        legend = ', '.join(f"{name.replace('_', ' ')} ({palette[name][0]})" for name in names)
        result.append((f'Fine texture · eligible 8×8 patch centers · {legend}', Image.fromarray(overlay)))
    if regional and regional.get('kind') in ('frontal', 'pose', 'silhouette'):
        from .regional_sharpness import interior, region_labels
        names, labels = region_labels(regional, mask)
        supported = interior(mask)
        colors = ((0, 190, 255), (255, 170, 0), (110, 230, 120), (255, 110, 180))
        overlay = np.repeat((pixels//4)[:, :, None], 3, axis=2)
        for index, color in enumerate(colors, 1):
            selected = supported & (labels == index)
            overlay[selected] = (pixels[selected, None].astype(np.uint16) + color) // 2
        legend = ', '.join(f"{name.replace('_', ' ')} ({color})"
                           for name, color in zip(names, ('cyan', 'amber', 'green', 'pink'), strict=True))
        result.append((f'Regional · eligible 5×5 centers · {legend}', Image.fromarray(overlay)))
    return result


def reconstruct(source, kind, record, retry=None, *, body_mask=None):
    if kind == 'face':
        # Restore similarity_matrix's dtype after JSON. Spline36 inverts the
        # transform in that precision, which affects the rounded display pixels.
        matrix = np.asarray(record['matrix'], np.float32)
        method = record['filter']
        if matrix.shape != (2,3) or not np.isfinite(matrix).all() or method not in FACE_FILTERS:
            raise ValueError('Invalid recorded face alignment.')
        rgb = warp_face(np.asarray(source), matrix, method)
        pixels = display_pixels(rgb.astype(np.float32) @ LUMA)
        if 'delta' in record:
            pixels ^= _decode(record['delta'], pixels.size).reshape(pixels.shape)
        support = unpack_mask(record['support'], pixels.shape)
    else:
        from .model_input_quality import body_input
        from .sapiensid_v1 import preprocess
        up, down = record['resize']
        if up not in UPSCALE or down not in DOWNSCALE:
            raise ValueError('Invalid recorded body resize.')
        region = body_mask if record.get('masked_region') else None
        owned = body_mask if record.get('masked_input') else None
        if body_mask is None and (record.get('masked_region') or record.get('masked_input')):
            raise ValueError('The measured body mask is unavailable for this observation.')
        if 'encoder_mask' in record:  # Previous inline preview format.
            owned = unpack_mask(record['encoder_mask'], (source.height, source.width))
        gray, valid = body_input(source, region, owned, BodyResize(up, down), preprocess)
        pixels = display_pixels(gray.numpy())
        if 'support' in record:
            support = unpack_mask(record['support'], pixels.shape)
        else:
            support = valid.numpy()
            if hashlib.sha256(np.packbits(support)).hexdigest() != record['support_digest']:
                raise ValueError('Replayed body mask differs from the measured support.')
    if hashlib.sha256(pixels).hexdigest() != record['digest']:
        raise ValueError('Replayed luminance differs from the measured input.')
    layers = _layers(pixels, support, retry, record.get('regional_layout'), record.get('texture_layout'))
    if kind == 'body' and 'body_edges' in record:
        from .model_input_quality import body_edge_luminance
        raw = body_edge_luminance(source, BodyResize(up, down), gray.numpy(), owned is not None)
        layers.extend(_edge_layers(raw, record['body_edges']))
    return layers


def load(previews, row, scope, quality):
    kind = row['kind']
    face = kind == 'face'
    evidence = {} if face else None
    frame, caption = previews.image(kind, row['id'], scope, (None, 'Sharpness input'),
                                    full=face, face_evidence=evidence)
    if frame is None:
        return [], caption
    with frame:
        record = quality['sharpness_preview']
        body_mask = None
        if not face and (record.get('masked_region') or record.get('masked_input')):
            from contextlib import closing
            from .inspection_runtime import open_readonly
            from .retained_body_masks import mask_pixels
            with closing(open_readonly(previews.config.database)) as db:
                saved = db.execute('SELECT mask FROM body_quality_masks WHERE observation=?', (row['id'],)).fetchone()
            if saved is not None:
                body_mask = mask_pixels(saved[0], *frame.size)
        images = reconstruct(frame, kind, record, quality.get('face_edge_retry'), body_mask=body_mask)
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

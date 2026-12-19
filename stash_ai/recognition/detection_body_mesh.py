"""Small immutable snapshots of the triangles used for RF mesh evidence."""
import numpy as np

COLORS = ((40, 226, 255), (255, 174, 45))
MAX_TRIANGLES = 6000


def pack(xy, faces, plane, size):
    """Thin dense projected regions for readability. Never invent triangle edges."""
    triangles = xy[faces]
    if len(triangles) > MAX_TRIANGLES:
        a, b = triangles[:, 1]-triangles[:, 0], triangles[:, 2]-triangles[:, 0]
        area = np.abs(a[:, 0]*b[:, 1] - a[:, 1]*b[:, 0])
        order = np.argsort(-area, kind='stable')
        center = triangles.mean(axis=1)[order]
        cell = max(3, max(size)/180)
        _, keep = np.unique(np.floor(center / cell), axis=0, return_index=True)
        triangles = triangles[order[np.sort(keep)[:MAX_TRIANGLES]]]
    return (np.asarray(triangles, dtype=np.float32).tobytes(), plane.shape,
            np.packbits(plane).tobytes())


def draw(image, mesh, color):
    import cv2
    from PIL import Image
    from .detection_masks import paint_mask
    data, shape, packed = mesh
    plane = np.unpackbits(np.frombuffer(packed, np.uint8), count=shape[0]*shape[1]).reshape(shape)
    cover = cv2.resize(plane, image.size, interpolation=cv2.INTER_NEAREST)
    paint_mask(image, cover.astype(bool), color, opacity=.08)
    triangles = np.frombuffer(data, np.float32).reshape(-1, 3, 2)
    alpha = np.zeros_like(cover)
    cv2.polylines(alpha, np.rint(triangles*8).astype(np.int32), True, 145,
                  max(1, round(max(image.size)/1400)), lineType=cv2.LINE_AA, shift=3)
    with Image.fromarray(alpha) as strokes:
        image.paste(color, (0, 0, *image.size), strokes)

"""Measure only the new seam through previously connected foreground."""
import numpy as np


def support(image, original, candidate):
    import cv2
    scale = min(1., 768/max(image.size))
    size = tuple(max(1, round(d*scale)) for d in image.size)
    def plane(mask):
        return cv2.resize(mask.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST)

    old, new = plane(original), plane(candidate)
    # Ignore the old silhouette, image edge and detached components.
    core = cv2.erode(old, np.ones((13, 13), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0)
    seam = core & new & (1 - cv2.erode(new, np.ones((3, 3), np.uint8)))
    y, x = np.nonzero(seam)
    if len(x) < 12:
        return None
    blurred = cv2.GaussianBlur(new.astype(np.float32), (5, 5), 1.)
    dx, dy = [cv2.Sobel(blurred, cv2.CV_32F, a, b)[y, x] for a, b in ((1, 0), (0, 1))]
    length = np.hypot(dx, dy)
    stable = length > .5
    if stable.sum() < 12:
        return None
    def grid(pos, direction):
        location = pos[stable, None] + np.arange(-6, 7) * (direction[stable]/length[stable])[:, None]
        return np.rint(location).astype(int)

    with image.convert('RGB') as frame:
        rgb = cv2.resize(np.asarray(frame), size, interpolation=cv2.INTER_AREA)
    pixels = cv2.GaussianBlur(rgb, (3, 3), .65)[grid(y, dy), grid(x, dx)].astype(np.float32)
    # Sample colour transitions along the normal, including isoluminant boundaries.
    strength = np.linalg.norm(pixels[:, 2:] - pixels[:, :-2], axis=2)
    peak = strength.max(1)
    usable = peak >= 32.
    if usable.sum() < max(12, .45 * len(peak)):
        return None
    contrast = strength[usable]
    aligned = contrast[:, 3:8].max(1) / peak[usable]
    offsets = contrast.argmax(1) - 5
    shifted = max(float(np.mean(offsets < -2)), float(np.mean(offsets > 2)))
    return dict(samples=int(usable.sum()), alignment=round(float(aligned.mean()), 4),
                shifted=round(shifted, 4), conflict=bool(shifted >= .8 and aligned.mean() < .20))

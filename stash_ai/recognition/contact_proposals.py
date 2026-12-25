"""Find a foreground pair in a clip explicitly known to have two subjects.

These are alternative local observations. No detector thresholds are changed in
the ordinary VTT pipeline. Preserve native masks, rank on a small common grid.
"""

from dataclasses import dataclass
import math
import zlib

import numpy as np


@dataclass(frozen=True, eq=False)
class Region:
    view: str
    instance: int
    score: float
    bounds: tuple[int, int, int, int]
    size: tuple[int, int]
    grid: np.ndarray
    packed: bytes

    @property
    def key(self):
        return self.view, self.instance

    def mask(self):
        w, h = self.size
        raw = np.frombuffer(zlib.decompress(self.packed), np.uint8)
        return np.unpackbits(raw, count=w * h).reshape(h, w)


@dataclass(frozen=True)
class Pair:
    regions: tuple[Region, Region]
    score: float
    overlap: float
    contact: float = 0.0
    coverage: float = 0.0

    @property
    def box_iou(self):
        x, y, r, b = self.regions[0].bounds
        a, c, u, v = self.regions[1].bounds
        common = max(0, min(r, u) - max(x, a)) * max(0, min(b, v) - max(y, c))
        return common / max(1, (r - x) * (b - y) + (u - a) * (v - c) - common)


def regions(view, instances, turns=0):
    """Stream (id, confidence, mask) from one view. Rotate pixels back first."""
    import cv2

    if turns not in range(4):
        raise ValueError("invalid quarter turn")
    for idx, score, raw in instances:
        if not math.isfinite(score) or not 0.1 <= score <= 1:
            continue
        if raw.ndim != 2 or not raw.size or raw.dtype.kind not in "bu":
            raise ValueError("expected a binary 2D mask")
        mask = np.ascontiguousarray(np.rot90(raw, -turns), dtype=np.uint8)
        grid = cv2.resize(mask, (96, 64), interpolation=cv2.INTER_NEAREST)
        if grid.max() > 1:
            raise ValueError("expected binary mask values")
        if grid.sum() < 30:
            continue
        x, y, w, h = cv2.boundingRect(mask)
        yield Region(
            view,
            int(idx),
            float(score),
            (x, y, x + w, y + h),
            mask.shape[::-1],
            grid,
            zlib.compress(np.packbits(mask).tobytes(), 1),
        )


def from_segmenter(net, image, name, turns):
    """Consume only within the model's single-frame context."""
    from PIL import Image
    from contextlib import nullcontext

    ops = (
        None,
        Image.Transpose.ROTATE_90,
        Image.Transpose.ROTATE_180,
        Image.Transpose.ROTATE_270,
    )
    if turns not in range(4):
        raise ValueError("invalid quarter turn")
    with image.transpose(ops[turns]) if turns else nullcontext(image) as frame:
        with net.frame(frame):

            def unpack():
                for index, score, bits in zip(
                    net.instance_ids, net.scores, net.masks, strict=True
                ):
                    yield (
                        index,
                        score,
                        np.unpackbits(bits, count=frame.width * frame.height).reshape(
                            frame.height, frame.width
                        ),
                    )

            return list(regions(f"{name}/{turns}", unpack(), turns))


def _diverse(quality, i, j, common, area, confidence, limit):
    """Keep distinct explanations when many queries return the same mask.

    Cluster regions against fixed representatives, not connected components.
    This avoids joining two different people through one intermediate mask.
    Always preserve the highest score and fill spare slots in score order.
    """
    order = np.argsort(-quality, kind="stable")
    order = order[quality[order] > 0]
    if len(order) <= limit or limit == 1:
        return order[:limit]
    labels = np.full(len(area), -1, dtype=int)
    for k in np.argsort(-confidence, kind="stable"):
        if labels[k] == -1:
            same = common[k] >= 0.6 * (area[k] + area - common[k])
            labels[same & (labels == -1)] = k
    first = labels[i[order]]
    second = labels[j[order]]
    code = np.minimum(first, second) * len(area) + np.maximum(first, second)
    # Reserve space for refinement of the leading hypotheses too.
    unique = np.sort(np.unique(code, return_index=True)[1])
    keep = np.zeros(len(order), dtype=bool)
    keep[unique[: (limit + 1) // 2]] = True
    keep[np.flatnonzero(~keep)[: limit - int(keep.sum())]] = True
    return order[keep]


def rank(pool, *, limit=80):
    """Balance confidence, area, centrality and touching silhouettes.

    A camera cut can show two distant opponents. Contact is a capped bonus.
    A merged silhouette and a small part of itself must not win as a pair.
    """
    import cv2

    if not 1 <= limit <= 256:
        raise ValueError("invalid contact shortlist size")
    views = {}
    for region in pool:
        views.setdefault(region.view, []).append(region)
    if len(views) > 8:
        raise ValueError("too many detector views")
    # Cap pairwise work, even for thousands of low-confidence background hits.
    items = [
        r
        for name in sorted(views)
        for r in sorted(
            views[name], key=lambda m: (-m.score * int(m.grid.sum()), m.key)
        )[:96]
    ]
    items.sort(key=lambda m: m.key)
    if len(items) < 2:
        return []
    if len({r.key for r in items}) != len(items) or len({r.size for r in items}) != 1:
        raise ValueError("duplicate or misaligned contact proposal")
    grids = np.stack([r.grid for r in items])
    n, h, w = grids.shape
    area = grids.sum((1, 2), dtype=float)
    y = (grids.sum(2) @ np.arange(h)) / area / h
    x = (grids.sum(1) @ np.arange(w)) / area / w
    score = np.array([r.score for r in items])
    flat = grids.reshape(n, -1).astype(np.float32)
    common = flat @ flat.T
    i, j = np.triu_indices(n, 1)
    small = np.minimum(area[i], area[j])
    overlap = common[i, j] / small
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    borders = (
        np.stack([cv2.dilate(m, kernel) for m in grids])
        .reshape(n, -1)
        .astype(np.float32)
        @ flat.T
        - common
    )
    contact = (borders[i, j] + borders[j, i]) / (12 * np.sqrt(small))
    center = np.hypot((x[i] + x[j]) / 2 - 0.5, (y[i] + y[j]) / 2 - 0.5)
    balance = small / np.maximum(area[i], area[j])
    quality = np.sqrt(area[i] * area[j] * score[i] * score[j]) / (h * w)
    quality *= (
        np.exp(-4 * center)
        * balance**0.25
        * (1 - overlap) ** 2
        * (1 + np.minimum(contact, 1))
    )
    quality[overlap >= 0.35] = 0
    return [
        Pair(
            (items[i[t]], items[j[t]]),
            float(quality[t]),
            float(overlap[t]),
            min(2.0, float(contact[t])),
            float((area[i[t]] + area[j[t]] - common[i[t], j[t]]) / (h * w)),
        )
        for t in _diverse(quality, i, j, common, area, score, limit)
    ]

"""Rasterize explicitly reviewed native-pixel contours without model inference."""

import base64
import zlib

import numpy as np


def outlines(size, polygons):
    import cv2

    if not isinstance(polygons, list) or len(polygons) != 2:
        raise ValueError("outline both participants")
    width, height = size
    masks, regions = [], []
    for index, points in enumerate(polygons):
        if (
            not isinstance(points, list)
            or not 3 <= len(points) <= 512
            or any(
                not isinstance(pt, list)
                or len(pt) != 2
                or any(type(c) is not int for c in pt)
                or not (0 <= pt[0] < width and 0 <= pt[1] < height)
                for pt in points
            )
        ):
            raise ValueError("expected 3 to 512 native pixel vertices per silhouette")
        coords = np.asarray(points, dtype=np.int32)
        if cv2.contourArea(coords) < 1:
            raise ValueError("degenerate contact outline")
        mask = np.zeros((height, width), dtype=np.uint8)
        cv2.fillPoly(mask, [coords], 1)
        masks.append(mask)
        x, y, w, h = cv2.boundingRect(mask)
        bits = zlib.compress(np.packbits(mask).tobytes(), level=1)
        regions.append(dict(
            view="manual", instance=index, score=None, bounds=(x, y, x + w, y + h),
            mask=base64.b64encode(bits).decode("ascii"),
        ))
    shared = np.count_nonzero(masks[0] & masks[1])
    if shared >= 0.35 * min(np.count_nonzero(m) for m in masks):
        raise ValueError("contact outlines overlap too much")
    return regions

"""Rank original fixture crops against controlled blur, within and across photos.

Run with python -m benchmarks.benchmark_detail_sharpness. Original fixture
crops have no human sharpness labels. Scores here are ordering diagnostics.
"""
from collections import defaultdict
import json

import cv2
import numpy as np

from benchmarks.benchmark_split_sharpness import samples
from stash_ai.recognition.blur_quality import measure


def metrics(pixels, mask):
    quality = measure(pixels, mask)
    # Independent reference, kept entirely out of recognition and selection.
    interior = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8),
                         borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
    laplacian = cv2.Laplacian(pixels.astype(np.float32), cv2.CV_32F)
    return dict(detail=quality['detail_sharpness'], directional=quality['directional_sharpness'],
                legacy=quality['sharpness'],
                laplacian=float(np.var(laplacian[interior])) if interior.any() else None)


def run():
    groups = defaultdict(list)
    for name, kind, pixels, mask in samples():
        source = name.rsplit('-', 2)[0]
        original = metrics(pixels, mask)
        for label, blurred in [('horizontal_5', cv2.blur(pixels, (5, 1))),
                               ('vertical_5', cv2.blur(pixels, (1, 5))),
                               ('defocus_sigma_2', cv2.GaussianBlur(pixels, (0, 0), 2))]:
            groups[kind, label].append((source, original, metrics(blurred, mask)))
    result = {}
    for (kind, blur), rows in groups.items():
        scores = {}
        reference_metrics = ('detail', 'legacy', 'laplacian')
        eligible = [(src, a, b) for src, a, b in rows
                    if all(a[k] is not None and b[k] is not None for k in reference_metrics)]
        for key in (*reference_metrics, 'directional'):
            paired = [a[key] > b[key] for _, a, b in rows if a[key] is not None and b[key] is not None]
            cross = [(float(a[key] > b[key]) + float(a[key] == b[key])*.5)
                     for s, a, _ in eligible for t, _, b in eligible
                     if s != t and a[key] is not None and b[key] is not None]
            scores[key] = dict(paired_correct=sum(paired), paired_available=len(paired),
                               cross_photo_pairs=len(cross), cross_photo_auc=sum(cross)/len(cross) if cross else None)
        result.setdefault(kind, {})[blur] = dict(total=len(rows), metrics=scores)
    return result


if __name__ == '__main__':
    print(json.dumps(run(), indent=2, allow_nan=False))

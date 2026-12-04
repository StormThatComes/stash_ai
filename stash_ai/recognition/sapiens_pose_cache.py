"""Reuse independent top-down predictions by exact frame pixels and person box."""
from itertools import groupby

import numpy as np

from .inference_cache import cache_prefix, current, fingerprint, many


def predict(frames, contract, calculate):
    store = current()
    if store is None:
        return calculate(frames)

    jobs = []
    image_keys = {}
    outputs = []
    for frame, (image, bounds) in enumerate(frames):
        outputs.append((np.empty((len(bounds), 17, 2), np.float32),
                        np.empty((len(bounds), 17), np.float32)))
        if not len(bounds):
            continue
        boxes = np.asarray(bounds, dtype=np.float32)
        if boxes.shape != (len(bounds), 4) or not np.isfinite(boxes).all() or np.any(boxes[:, 2:] <= boxes[:, :2]):
            raise ValueError('Sapiens Pose requires finite, non-empty person boxes.')
        if id(image) not in image_keys:
            image_keys[id(image)] = fingerprint(image)
        jobs.extend((frame, index, box) for index, box in enumerate(boxes))

    def key(job):
        frame, _, box = job
        return fingerprint((image_keys[id(frames[frame][0])], box))

    def misses(pending):
        groups = [(frame, list(items)) for frame, items in groupby(pending, key=lambda job: job[0])]
        legacy = {}
        if store.by_stage.get('raw_sapiens'):
            prefix = cache_prefix('raw_sapiens', contract)
            keys = {frame: prefix + ':' + fingerprint(frames[frame]) for frame, _ in groups}
            old = store.get_many(list(keys.values()))
            legacy = {frame: old[k] for frame, k in keys.items() if k in old}
        required = [(frame, items) for frame, items in groups if frame not in legacy]
        batches = [(frames[frame][0], [box for _, _, box in items]) for frame, items in required]
        computed = calculate(batches) if batches else []
        if len(computed) != len(required):
            raise ValueError('Sapiens Pose returned an incompatible frame count.')
        fresh = dict(zip((frame for frame, _ in required), computed))
        result = []
        for frame, items in groups:
            if frame in legacy:
                points, scores = legacy[frame]
                result.extend((points[i], scores[i]) for _, i, _ in items)
            else:
                points, scores = fresh[frame]
                if points.shape != (len(items), 17, 2) or scores.shape != (len(items), 17):
                    raise ValueError('Sapiens Pose returned incompatible person predictions.')
                result.extend(zip(points, scores))
        return result

    for (frame, index, _), (points, scores) in zip(jobs, many('raw_sapiens_box', contract, jobs, misses, key=key)):
        outputs[frame][0][index] = points
        outputs[frame][1][index] = scores
    return outputs

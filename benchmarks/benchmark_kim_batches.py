"""Measure single-crop and grouped Kim inference on the same masked subjects."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from stash_ai.recognition import inference_cache, kim_blur, kim_policy
from stash_ai.recognition.config import load, plain


def subjects():
    # Two padded groups. Different cropping, offsets and asymmetric masks
    # expose an accidental reordering or a mask shared by neighboring rows.
    rng = np.random.default_rng(42)
    for name, sizes in [('face', [(108, 108), (111, 104)]),
                        ('body', [(243, 140), (250, 133)])]:
        group = []
        for i, (h, w) in enumerate(sizes):
            pixels = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
            mask = np.zeros((h, w), np.uint8)
            start = i * w // 3
            mask[h//8:7*h//8, start:start+w//2] = 1
            group.append(kim_blur.prepare(pixels, mask, name))
        yield group


def compare(model, batch, repeats):
    import torch
    from stash_ai.recognition.kim_preview import render
    config = model.config
    groups = list(subjects())
    cuda = torch.device(model.device).type == 'cuda'

    def run(size):
        data = plain(config.data)
        data['execution']['kim_batch_size'] = size
        model.config = replace(config, data=data)
        def frame():
            return [item for group in groups for item in model.measure_many(group)]
        frame()
        if cuda:
            torch.cuda.synchronize(model.device)
            torch.cuda.reset_peak_memory_stats(model.device)
        times = []
        for _ in range(repeats):
            start = perf_counter()
            result = frame()
            if cuda:
                torch.cuda.synchronize(model.device)
            times.append((perf_counter() - start) * 1000)
        return result, dict(batch_size=size, median_ms_per_frame=median(times),
                            peak_allocated_bytes=torch.cuda.max_memory_allocated(model.device) if cuda else None)

    try:
        with inference_cache.using(None):
            serial, first = run(1)
            grouped, second = run(batch)
    finally:
        model.config = config
    decisions = boundaries = changed_geometry = 0
    drift = 0.
    for a, b in zip(serial, grouped, strict=True):
        if not kim_policy.measured(a) or not kim_policy.measured(b):
            raise ValueError('The comparison requires valid scores for all four subjects.')
        with render(a['preview']) as left, render(b['preview']) as right:
            outside_a = np.all(np.asarray(left) == 34, axis=2)
            outside_b = np.all(np.asarray(right) == 34, axis=2)
            changed_geometry += int(a['size'] != b['size'] or a['region'] != b['region']
                                    or not np.array_equal(outside_a, outside_b))
        policy = config.data['detection'] if a['region'] == 'face' else config.data['sapiensid']['collection']
        decisions += int(kim_policy.failure(a, policy) != kim_policy.failure(b, policy))
        for key, name in kim_policy.CAPS.items():
            drift = max(drift, abs(a[name] - b[name]))
            for cap in (a[name] - 1e-6, a[name], a[name] + 1e-6):
                if 0 < cap <= 1:
                    limits = {key: cap}
                    boundaries += int(kim_policy.failure(a, limits) != kim_policy.failure(b, limits))
    return dict(device=str(model.device), repeats=repeats, subjects=len(serial), serial=first, grouped=second,
                geometry_changes=changed_geometry, configured_decision_changes=decisions,
                boundary_decision_changes=boundaries, max_absolute_drift=drift)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--batch', type=int, choices=range(2, 17), default=4)
    parser.add_argument('--repeats', type=int, default=10)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error('Use at least one repeat.')
    config = load(args.config, device=args.device)
    data = plain(config.data)
    data['models']['download_missing'] = False
    model = kim_blur.Estimator(replace(config, data=data))
    try:
        model._load()
        print(json.dumps(compare(model, args.batch, args.repeats), indent=2))
    finally:
        model.close()


if __name__ == '__main__':
    main()

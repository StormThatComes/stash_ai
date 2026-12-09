"""Paired blur sensitivity at encoder scale. Run with python -m benchmarks.benchmark_body_edge_width."""
from collections import defaultdict
import json

import cv2
import numpy as np
from PIL import Image
import torch

from benchmarks.benchmark_regional_sharpness import samples
from benchmarks.benchmark_split_sharpness import DATA
from stash_ai.recognition.body_edge_width import measure
from stash_ai.recognition.encoder_resize import BodyResize
from stash_ai.recognition.model_input_quality import body_input
from stash_ai.recognition.sapiensid_v1 import preprocess, square_resize


def controls():
    y, x = np.indices((384, 384))
    body = ((x-188)/145)**2 + ((y-191)/175)**2 < 1
    shade = 126 + 42*np.sin((x+.25*y)/14) + 8*np.cos(y/43)
    seams = np.zeros(body.shape, np.float32)
    for cx, cy in ((98,113), (250,119), (173,169), (247,242), (129,265), (220,310)):
        seams[(abs(x-cx)<16) & (abs(y-cy)<20)] = 73
    logo = np.zeros_like(seams)
    logo[167:179,167:181] = 73
    background = 50+145*((x//22+y//31) % 2)
    return body, dict(shade=shade, small_logo=shade+logo, seams_flat=127+seams,
                      seams_shaded=shade+seams, textured_background=np.where(body, shade, background))


def paired(gray, support, real, geometry, region):
    result = {}
    for key, image in (('original', gray), ('gaussian_2', cv2.GaussianBlur(gray, (0,0), 2)),
                       ('horizontal_5', cv2.blur(gray, (5,1))), ('vertical_5', cv2.blur(gray, (1,5)))):
        evidence, _ = measure(image, support, real, geometry)
        result[key] = evidence[region]['width_px']
    return result


def outline_example():
    # A high-contrast subject on a light background, with an approximate external contour.
    case = json.loads((DATA/'labels.json').read_text())['silhouette-solo']['people'][0]
    with Image.open(DATA/'silhouette-solo.jpg') as source, source.crop(tuple(case['box'])) as crop:
        binary = (np.asarray(crop.convert('L')) < 212).astype(np.uint8)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((3,3), np.uint8))
        components, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        silhouette = np.zeros_like(binary)
        cv2.drawContours(silhouette, [max(components, key=cv2.contourArea)], -1, 1, cv2.FILLED)
        gray, real = body_input(crop, None, None, BodyResize(), preprocess)
        mask = square_resize(torch.from_numpy(silhouette[None]).float(), fill=0)[0].numpy() >= .5
        return paired(gray.numpy(), mask & real.numpy(), real.numpy(), mask, 'outline')


def run():
    mask, inputs = controls()
    real = np.ones_like(mask)
    synthetic = {key: paired(np.clip(pixels, 0, 255).astype(np.uint8).astype(np.float32), mask, real, mask, 'interior')
                 for key, pixels in inputs.items()}
    groups = defaultdict(list)
    for kind, crop, foreground, _ in samples():
        gray, valid = body_input(crop, foreground, None, BodyResize(), preprocess)
        # Whole crops exercise blur response including background. Production requires foreground.
        key = 'whole_crop_control_including_background' if foreground is None else kind
        support = valid.numpy()
        groups[key].append(paired(gray.numpy(), support, support, support, 'interior'))
    summary = {}
    for key, rows in groups.items():
        stats = dict(total=len(rows), supported_original=sum(row['original'] is not None for row in rows))
        for blur in ('gaussian_2', 'horizontal_5', 'vertical_5'):
            pairs = [(r['original'], r[blur]) for r in rows if r['original'] is not None and r[blur] is not None]
            stats[blur] = dict(paired=len(pairs), wider=sum(b>a for a,b in pairs),
                               median_px=np.median(pairs, axis=0).round(2).tolist() if pairs else [])
        summary[key] = stats
    return dict(controls=synthetic, annotated_crops=summary, approximate_outline=outline_example())


if __name__ == '__main__':
    print(json.dumps(run(), indent=2, allow_nan=False))

"""Paired blur sensitivity on annotated person crops and partial limb silhouettes.

Run with python -m benchmarks.benchmark_regional_sharpness. The annotations
supply sparse pose points. The originals have no human sharpness labels.
"""
from collections import defaultdict
import json

import cv2
import numpy as np
from PIL import Image, ImageDraw

from benchmarks.benchmark_split_sharpness import DATA
from stash_ai.recognition import regional_sharpness
from stash_ai.recognition.blur_quality import measure as multiscale
from stash_ai.recognition.encoder_resize import BodyResize
from stash_ai.recognition.model_input_quality import body_input
from stash_ai.recognition.person_geometry import body_points
from stash_ai.recognition.sapiensid_v1 import preprocess


def joints(person):
    points = [[-1, -1] for _ in range(17)]
    if person.get('head'):
        points[0] = person['head']
    for name, first in (('shoulder',5), ('elbow',7), ('wrist',9), ('hip',11), ('knee',13), ('ankle',15)):
        for i, point in enumerate(person['joints'].get(name, [])[:2], first):
            points[i] = point
    return body_points(dict(bounds=person['box'], keypoints=points), anatomical=True)


def samples():
    labels = json.loads((DATA/'labels.json').read_text())
    contours = json.loads((DATA/'limb_contours.json').read_text())
    for name, case in labels.items():
        with Image.open(DATA/(name+'.jpg')) as image:
            for index, person in enumerate(case['people']):
                box = person['box']
                points = joints(person)
                with image.crop(box) as crop:
                    yield 'person_crop', crop, None, points
                    limbs = [p for p in contours.get(name, []) if p['person'] == index]
                    if limbs:
                        with Image.new('1', image.size) as mask:
                            for limb in limbs:
                                ImageDraw.Draw(mask).polygon([tuple(p) for p in limb['points']], fill=1)
                            with mask.crop(box) as local:
                                yield 'partial_limb_mask', crop, np.asarray(local, bool), points


def run(floor=10.):
    measurements = defaultdict(list)
    resize = BodyResize()
    for group, crop, mask, points in samples():
        pixels, valid = body_input(crop, mask, None, resize, preprocess)
        pixels, valid = pixels.numpy(), valid.numpy()
        layout = regional_sharpness.body_layout(points, crop.size, resize, valid if mask is not None else None)
        scores = {}
        for label, image in (('original', pixels), ('horizontal_5px', cv2.blur(pixels,(5,1))),
                             ('vertical_5px', cv2.blur(pixels,(1,5))),
                             ('gaussian_sigma_2', cv2.GaussianBlur(pixels,(0,0),2))):
            scores[label] = regional_sharpness.measure(image, valid, layout)['regional_sharpness']
        scores['original_multiscale'] = multiscale(pixels, valid)['detail_sharpness']
        measurements[group].append(scores)
    groups = {}
    for group, rows in measurements.items():
        summary = dict(total=len(rows), multiscale_available=sum(r['original_multiscale'] is not None for r in rows),
                       regional_available=sum(r['original'] is not None for r in rows))
        for label in ('horizontal_5px', 'vertical_5px', 'gaussian_sigma_2'):
            pairs = [(r['original'], r[label]) for r in rows if r['original'] is not None and r[label] is not None]
            summary[label] = dict(paired=len(pairs), lower=sum(b<a for a,b in pairs),
                                  original_below_floor=sum(a<floor for a,b in pairs),
                                  blurred_below_floor=sum(b<floor for a,b in pairs),
                                  medians=np.median(pairs,axis=0).round(2).tolist() if pairs else [])
        groups[group] = summary
    return dict(method=regional_sharpness.METHOD, floor=floor, groups=groups)


if __name__ == '__main__':
    print(json.dumps(run(), indent=2, allow_nan=False))

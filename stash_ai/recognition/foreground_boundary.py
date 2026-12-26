"""Recheck a short torso crossing against independent scene context."""
from collections import defaultdict
import json
import math

import numpy as np

from .body_identity import independent, quality
from .cue_gaps import blockers
from .foreground_crossing import proposal, torso
from .foreground_motion import signature
from .perspective_shots import change


def nearby(a, b):
    x, y = [json.loads(r['geometry']).get('bounds') for r in (a, b)]
    if not x or not y:
        return False
    size = min(math.hypot(r - l, t - u) for l, u, r, t in (x, y))
    return size > 0 and math.dist([(x[0] + x[2]) / 2, (x[1] + x[3]) / 2],
                                  [(y[0] + y[2]) / 2, (y[1] + y[3]) / 2]) < .3 * size


def continuous(scene, a, b, control):
    """The two independent context matches never become identity witnesses."""
    x, y = signature(a), signature(b)
    if (not x or not y or quality(a).get('frame_size') != quality(b).get('frame_size')
            or b['cue'] != b['scene_offset']):
        return False
    images = [np.frombuffer(raw, np.uint8).astype(float).reshape(-1, 3) for raw in (x, y)]
    if change(*images, adjacent=True) != 'continuous':
        return False
    context = []
    for r in scene.by_cue[a['cue']]:
        if r is a or r is control or quality(r).get('query_only'):
            continue
        for s in scene.by_cue[b['cue']]:
            if s is b or s is control or quality(s).get('query_only'):
                continue
            value = scene.score(r, s)
            if (value >= scene.floor + max(.15, 2 * scene.margin)
                    and value - max(scene.rival(r, s), scene.rival(s, r)) >= scene.margin
                    and len(independent([r, s], scene.settings)) == 2):
                context.append((r, s))
    return len(context) >= 2 and any(nearby(r, s) for r, s in context)


def crossings(db, scene, first, second, expected):
    cfg = scene.settings
    if (cfg['contact_max_people'] < 2 or not cfg.get('scene_match_bonus')
            or cfg['contact_max_hidden'] < 2 or scene.window < 4):
        return
    starts = [r for r in first + second if r['proof'].get('reason') == 'contact_birth_pending'
              and r['status'] == 'provisional' and r['linked_geometry'] and scene.eligible(r)
              and scene.mask(r)['separated'] and torso(r)]
    if not starts:
        return
    boundary = min(r['cue'] for r in second)
    regions = None
    for start in starts:
        for end in second:
            if (not 2 <= end['cue'] - start['cue'] <= min(4, cfg['contact_max_hidden'])
                    or not start['cue'] - 1 < boundary <= end['cue']
                    or end.get('face') or (end['status'], end['proof'].get('reason')) not in (
                        ('provisional', 'body_scene_core'), ('provisional', 'contact_birth_pending'),
                        ('withheld', 'mask_disputed_endpoint'))
                    or not scene.eligible(end) or not torso(end)):
                continue
            if regions is None:
                regions = defaultdict(list)
                for rows in (first, second):
                    faces = {}
                    blockers(db, rows[0]['scan'], expected, face_regions=faces)
                    offset = rows[0].get('scene_offset', 0)
                    for cue, boxes in faces.items():
                        regions[cue + offset].extend(boxes)
            result = proposal(scene, start, end, regions,
                              boundary=lambda a, b: continuous(scene, a, b, start))
            if result:
                owner, path, proof = result
                if len({r['scan'] for r in path}) != 2:
                    continue
                members = [r for r in path if scene.mask(r)]
                if not end['selected'] and end['person'] != start['person']:
                    owner = end['person'] or owner
                yield 'mask_boundary_path', [(owner, members), (start['person'], [start])], proof

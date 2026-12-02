"""Local pixel connectivity for an isolated head with one measured shoulder."""
import math

import numpy as np
from PIL import Image, ImageDraw


# Distances are in units of the shorter face side.
HEAD_ERROR = .10
PATH_RADIUS = .15
EDGE_RADIUS = .05
MAX_EDGE_PIXELS = 3.


def landmark_edge_pixels(scale):
    return min(MAX_EDGE_PIXELS, max(1., EDGE_RADIUS * scale))


def connected_path(person, mask, anatomy, head_points, landmarks, peers):
    """Check original foreground inside narrow anatomical bands, in source pixels."""
    from scipy.ndimage import label

    scale = anatomy['scale']
    radius = max(1, math.ceil(PATH_RADIUS * scale))
    edge = landmark_edge_pixels(scale)
    head, shoulder = anatomy['head'], anatomy['shoulder']
    neck = [head, anatomy['face_base'], anatomy['neck_probe'], shoulder]
    head_samples = [*head_points, *landmarks]
    paths = [neck, *([point, head] for point in head_samples)]
    samples = np.asarray([*head_samples, *neck])
    left, top, right, bottom = person['bounds']
    x0, y0 = np.maximum(np.floor(samples.min(axis=0)).astype(int) - radius, (left, top))
    x1, y1 = np.minimum(np.ceil(samples.max(axis=0)).astype(int) + radius + 1, (right, bottom))
    if x0 >= x1 or y0 >= y1:
        return 'outside_mask_bounds'

    def pixel(point):
        return math.floor(point[0]) - x0, math.floor(point[1]) - y0

    # Limit the search to the face/neck/shoulder region. A detour through an arm
    # or the rest of the silhouette cannot bridge a real neck break.
    band = Image.new('L', (x1-x0, y1-y0))
    draw = ImageDraw.Draw(band)
    for path in paths:
        vertices = [pixel(p) for p in path]
        draw.line(vertices, fill=1, width=2*radius+1)
        for x, y in vertices:
            draw.ellipse((x-radius, y-radius, x+radius, y+radius), fill=1)
    foreground = mask[y0-top:y1-top, x0-left:x1-left] & np.asarray(band, dtype=bool)
    for peer in peers:
        left_peer, top_peer, right_peer, bottom_peer = peer['bounds']
        left_peer, right_peer = max(x0, left_peer), min(x1, right_peer)
        top_peer, bottom_peer = max(y0, top_peer), min(y1, bottom_peer)
        if left_peer < right_peer and top_peer < bottom_peer:
            foreground[top_peer-y0:bottom_peer-y0, left_peer-x0:right_peer-x0] = False

    # Four-way connectivity preserves a break even when two regions touch at a corner.
    components, _ = label(foreground)
    height, width = components.shape

    def component(x, y):
        return components[y, x] if 0 <= x < width and 0 <= y < height else 0

    owner = component(*pixel(shoulder))
    if not owner or any(component(*pixel(p)) != owner for p in head_points):
        return 'disconnected_head_shoulder'
    outside = []
    for point in landmarks:
        x, y = pixel(point)
        if component(x, y) == owner:
            continue
        if left <= point[0] < right and top <= point[1] < bottom and mask[y+y0-top, x+x0-left]:
            return 'disconnected_face_landmark'
        outside.append((x, y))
    if len(outside) > 1:
        return 'multiple_landmarks_outside_mask'
    for x, y in outside:
        reach = math.floor(edge)
        if not any(component(x+dx, y+dy) == owner
                   for dy in range(-reach,reach+1) for dx in range(-reach,reach+1)
                   if dx*dx + dy*dy <= edge*edge):
            return 'landmark_far_from_mask_edge'
    return 'confirmed'

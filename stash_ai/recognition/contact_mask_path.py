"""Measure local face-to-shoulder connectivity on original foreground pixels."""
import math
from dataclasses import dataclass
from functools import cached_property

import numpy as np
from PIL import Image, ImageDraw


HEAD_ERROR = .10
PAIRED_HEAD_ERROR = .15
PATH_RADIUS = .15


def landmark_edge_pixels(scale):
    return min(3., max(1., .05 * scale))


@dataclass
class Component:
    pixels: np.ndarray
    left: int
    top: int

    def pixel(self, point):
        return math.floor(point[0]) - self.left, math.floor(point[1]) - self.top

    def contains(self, point):
        x, y = self.pixel(point)
        h, w = self.pixels.shape
        return 0 <= x < w and 0 <= y < h and bool(self.pixels[y, x])

    def distance(self, point):
        x, y = self.pixel(point)
        ys, xs = np.nonzero(self.pixels)
        return float(np.sqrt(np.min((xs-x)**2 + (ys-y)**2)))


def _intersection(a, b):
    if b is None:
        return None
    left, top = max(a[0], b[0]), max(a[1], b[1])
    right, bottom = min(a[2], b[2]), min(a[3], b[3])
    return (left, top, right, bottom) if left < right and top < bottom else None


def _crop(pixels, bounds, region):
    left, top, right, bottom = region
    return pixels[top-bounds[1]:bottom-bounds[1], left-bounds[0]:right-bounds[0]]


def anatomical_paths(head, shoulders, head_points, neck=()):
    if len(shoulders) == 1:
        paths = [[head, *neck, shoulders[0]]]
    else:
        middle = np.mean(shoulders, axis=0)
        paths = [[head, middle], *[[middle, point] for point in shoulders]]
    return paths + [[point, head] for point in head_points]


class ContactRegion:
    """The detected face and narrow bands along its measured head/shoulder geometry."""

    def __init__(self, face_box, paths):
        x, y, w, h = face_box
        self.face = (math.floor(x), math.floor(y), math.ceil(x+w), math.ceil(y+h))
        self.radius = max(1, math.ceil(PATH_RADIUS * min(w, h)))
        self.paths = paths
        self.pose = None
        if paths:
            points = np.concatenate(paths)
            low = np.floor(points.min(axis=0)).astype(int) - self.radius
            high = np.ceil(points.max(axis=0)).astype(int) + self.radius + 1
            self.pose = (*low, *high)

    @cached_property
    def band(self):
        left, top, right, bottom = self.pose
        image = Image.new('L', (right-left, bottom-top))
        draw = ImageDraw.Draw(image)
        radius = self.radius
        for path in self.paths:
            vertices = [(math.floor(x)-left, math.floor(y)-top) for x, y in path]
            draw.line(vertices, fill=1, width=2*radius+1)
            for x, y in vertices:
                draw.ellipse((x-radius, y-radius, x+radius, y+radius), fill=1)
        return np.asarray(image, dtype=bool)

    def intersects_box(self, bounds):
        return _intersection(bounds, self.face) is not None or _intersection(bounds, self.pose) is not None

    def face_edge_only(self, bounds, mask):
        """For a known face hit, exclude any foreground in the central rectangle."""
        left, top, right, bottom = self.face
        pad = max(1, math.ceil(.15 * min(right-left, bottom-top)))
        if min(right-left, bottom-top) <= 2*pad:
            return False
        core = _intersection(bounds, (left+pad, top+pad, right-pad, bottom-pad))
        return core is None or not np.any(_crop(mask, bounds, core))

    def mask_hits(self, bounds, mask):
        face = _intersection(bounds, self.face)
        pose = _intersection(bounds, self.pose)
        face_pixels = int(np.count_nonzero(_crop(mask, bounds, face))) if face else 0
        pose_pixels = 0
        if pose:
            foreign = _crop(mask, bounds, pose)
            pose_pixels = int(np.count_nonzero(foreign & _crop(self.band, self.pose, pose)))
        return face_pixels, pose_pixels

    def component(self, bounds, mask, seed, *, excluded_masks=()):
        from scipy.ndimage import label

        area = _intersection(bounds, self.pose)
        if area is None:
            return None
        foreground = _crop(mask, bounds, area) & _crop(self.band, self.pose, area)
        for peer_bounds, peer_mask in excluded_masks:
            shared = _intersection(area, peer_bounds)
            if shared:
                _crop(foreground, area, shared)[:] &= ~_crop(peer_mask, peer_bounds, shared)
        # Default four-neighbour connectivity excludes diagonal-only bridges.
        labels, _ = label(foreground)
        left, top, right, bottom = area
        x, y = math.floor(seed[0]), math.floor(seed[1])
        if not (left <= x < right and top <= y < bottom) or not labels[y-top, x-left]:
            return None
        return Component(labels == labels[y-top, x-left], left, top)


def _direct_entry(part, point, pose, mask, bounds):
    """Traverse each crossed pixel in order, splitting the segment at grid boundaries."""
    start, end = np.asarray(point), np.asarray(pose)
    delta = end - start
    cuts = {0., 1.}
    for a, b in zip(start, end):
        for grid in range(math.floor(min(a, b))+1, math.ceil(max(a, b))):
            cuts.add((grid-a)/(b-a))
    cuts = sorted(cuts)
    samples = [start, *(start+delta*((a+b)/2) for a,b in zip(cuts, cuts[1:])), end]
    entered = False
    left, top, right, bottom = bounds
    for sample in samples:
        if part.contains(sample):
            entered = True
        else:
            x, y = np.floor(sample).astype(int)
            if entered or (left <= x < right and top <= y < bottom and mask[y-top, x-left]):
                return False
    return entered


def connected_path(person, mask, region, scale, head_points, shoulders, landmarks):
    edge = landmark_edge_pixels(scale)
    single = len(shoulders) == 1
    part = region.component(person['bounds'], mask, shoulders[0])
    result = dict(reason='disconnected_head_shoulder', radius_fraction=PATH_RADIUS, landmark_edge_pixels=edge)
    if part is None or not all(part.contains(p) for p in [*head_points, *shoulders]):
        return result

    outside = [i for i, point in enumerate(landmarks) if not part.contains(point)]
    if len(outside) > 1:
        return dict(result, reason='multiple_landmarks_outside_mask')
    if not outside:
        return dict(result, reason='confirmed')
    index = outside[0]
    point = landmarks[index]
    distance = part.distance(point)
    result.update(outside_landmark_index=index, landmark_distance_pixels=distance)
    x, y = np.floor(point).astype(int)
    left, top, right, bottom = person['bounds']
    if left <= x < right and top <= y < bottom and mask[y-top, x-left]:
        return dict(result, reason='disconnected_face_landmark')
    if distance <= edge:
        return dict(result, reason='confirmed')
    if single and index < 3:
        # Detector order is right eye, left eye, nose; COCO order is nose, left eye, right eye.
        pose = head_points[2-index]
        residual = math.dist(point, pose)
        result.update(pose_distance_pixels=residual, direct_entry_limit_pixels=2*edge)
        if residual <= 2*edge and _direct_entry(part, point, pose, mask, person['bounds']):
            return dict(result, reason='confirmed', landmark_support='corresponding_pose_point')
    return dict(result, reason='landmark_far_from_mask_edge')

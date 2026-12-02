"""Measure local face-to-shoulder connectivity on original foreground pixels."""
import math
from dataclasses import dataclass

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


def _component(person, mask, paths, radius, seed, exclusions):
    """Label only the anatomical bands. Exclude distant boxes or nearby foreground."""
    from scipy.ndimage import label

    samples = np.concatenate(paths)
    left, top, right, bottom = person['bounds']
    x0, y0 = np.maximum(np.floor(samples.min(axis=0)).astype(int) - radius, (left, top))
    x1, y1 = np.minimum(np.ceil(samples.max(axis=0)).astype(int) + radius + 1, (right, bottom))
    if x0 >= x1 or y0 >= y1:
        return None

    band = Image.new('L', (x1-x0, y1-y0))
    draw = ImageDraw.Draw(band)
    for path in paths:
        vertices = [(math.floor(x)-x0, math.floor(y)-y0) for x, y in path]
        draw.line(vertices, fill=1, width=2*radius+1)
        for x, y in vertices:
            draw.ellipse((x-radius, y-radius, x+radius, y+radius), fill=1)
    foreground = mask[y0-top:y1-top, x0-left:x1-left] & np.asarray(band, dtype=bool)
    for bounds, foreign_mask in exclusions:
        left_peer, top_peer, right_peer, bottom_peer = bounds
        x, y = max(x0, math.floor(left_peer)), max(y0, math.floor(top_peer))
        end_x, end_y = min(x1, math.ceil(right_peer)), min(y1, math.ceil(bottom_peer))
        if x < end_x and y < end_y:
            region = foreground[y-y0:end_y-y0, x-x0:end_x-x0]
            if foreign_mask is None:
                region[:] = False
            else:
                region &= ~foreign_mask[y-top_peer:end_y-top_peer, x-left_peer:end_x-left_peer]

    # Default four-neighbour connectivity excludes diagonal-only bridges.
    labels, _ = label(foreground)
    x, y = math.floor(seed[0])-x0, math.floor(seed[1])-y0
    if not (0 <= x < x1-x0 and 0 <= y < y1-y0) or not labels[y, x]:
        return None
    return Component(labels == labels[y, x], x0, y0)


def _midpoint_paths(head, points):
    middle = np.mean(points, axis=0)
    return [[head, middle], *[[middle, point] for point in points]]


def supported_peer(peer, mask, points, scale, exclusion):
    """Corroborate a nearby peer using independent head and torso measurements."""
    head_points = [points[i] for i in range(5) if i in points]
    shoulders = [points[i] for i in (5, 6) if i in points]
    # A shoulderless peer can still have a measured head and both hips. The
    # foreground must connect those real regions without crossing the candidate.
    torso = shoulders or [points[i] for i in (11, 12) if i in points]
    if not head_points or (not shoulders and len(torso) != 2):
        return False
    head = np.mean(head_points, axis=0)
    if math.dist(head, np.mean(torso, axis=0)) < 6.:
        return False
    paths = _midpoint_paths(head, torso) + [[point, head] for point in head_points]
    if len(shoulders) == 1 and 1 in points and 2 in points:
        # A diagonal to one shoulder can leave a narrow neck. The measured eye
        # axis also bounds a bent route, including when the camera is rotated.
        across = points[1] - points[2]
        eye_span_squared = float(across @ across)
        if eye_span_squared >= 1.:
            shoulder = shoulders[0]
            neck = shoulder - across * ((shoulder-head) @ across / eye_span_squared)
            paths.append([head, neck, shoulder])
    part = _component(peer, mask, paths, max(1, math.ceil(PATH_RADIUS*scale)), torso[0], [exclusion])
    return part is not None and all(part.contains(p) for p in [*head_points, *torso])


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


def connected_path(person, mask, anatomy, head_points, shoulders, landmarks, exclusions):
    scale = anatomy['scale']
    edge = landmark_edge_pixels(scale)
    head = anatomy['head']
    single = len(shoulders) == 1
    paths = ([[head, anatomy['face_base'], anatomy['neck_probe'], shoulders[0]]] if single
             else _midpoint_paths(head, shoulders))
    paths.extend([point, head] for point in [*head_points, *landmarks])
    part = _component(person, mask, paths, max(1, math.ceil(PATH_RADIUS*scale)), shoulders[0], exclusions)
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

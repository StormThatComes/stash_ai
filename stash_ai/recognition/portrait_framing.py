"""Integer portrait geometry, including head-aware framing of retained people."""
from fractions import Fraction
import math


def aspect_size(width, height, ratio):
    """Fit the ratio without upscaling; use exact integer multiples when possible."""
    width, height = max(1, math.floor(width+1e-7)), max(1, math.floor(height+1e-7))
    fraction = Fraction(str(ratio)).limit_denominator(10000)
    unit_width, unit_height = fraction.numerator, fraction.denominator
    scale = min(width // unit_width, height // unit_height)
    if scale:
        return unit_width * scale, unit_height * scale
    # Arbitrary ratios and tiny sources cannot always be exact on a pixel grid.
    if width / height > ratio:
        width = max(1, min(width, round(height * ratio)))
    else:
        height = max(1, min(height, round(width / ratio)))
    return width, height


def face_bounds(size, box, policy):
    from .quality import PortraitFramingError
    x, y, width, height = box
    source_width, source_height = size
    if min(source_width, x + width) <= max(0., x) or min(source_height, y + height) <= max(0., y):
        raise PortraitFramingError('Portrait has no real face pixels.')
    wanted_width, wanted_height = width * (1 + 2 * policy['margin']), height * (1 + 2 * policy['margin'])
    ratio = policy['aspect_ratio']
    if ratio is not None:
        wanted_width, wanted_height = max(wanted_width, wanted_height * ratio), max(wanted_height, wanted_width / ratio)
        scale = min(1., source_width / wanted_width, source_height / wanted_height)
        wanted_width, wanted_height = wanted_width * scale, wanted_height * scale
        wanted_width, wanted_height = aspect_size(wanted_width, wanted_height, ratio)
    wanted_width, wanted_height = min(source_width, wanted_width), min(source_height, wanted_height)
    left = max(0., min(x + width / 2 - wanted_width / 2, source_width - wanted_width))
    top = max(0., min(y + height / 2 - wanted_height / 2, source_height - wanted_height))
    bounds = (int(left), int(top), min(source_width, math.ceil(left + wanted_width)),
              min(source_height, math.ceil(top + wanted_height)))
    if ratio is not None:
        # Round the origin, not both edges independently: dimensions stay fixed.
        bounds = (round(left), round(top), round(left)+wanted_width, round(top)+wanted_height)
    if bounds[2] <= bounds[0] or bounds[3] <= bounds[1]:
        raise PortraitFramingError('Portrait has no real source pixels.')
    return bounds


def matches_aspect(size, ratio):
    width, height = size
    fraction = Fraction(str(ratio)).limit_denominator(10000)
    if width >= fraction.numerator and height >= fraction.denominator:
        return width*fraction.denominator == height*fraction.numerator
    return width == max(1, round(height*ratio)) or height == max(1, round(width/ratio))


def _head(size, geometry, face_box=None):
    """COCO nose/eyes/ears plus clearance, mapped from source to retained pixels."""
    if not isinstance(geometry, dict):
        return None
    bounds, points = geometry.get('bounds'), geometry.get('keypoints')
    if not isinstance(bounds, (list, tuple)) or len(bounds) != 4:
        return None
    if any(type(v) not in (int, float) or not math.isfinite(v) for v in bounds):
        return None
    left, top, right, bottom = bounds
    if right <= left or bottom <= top:
        return None
    width, height = size
    if face_box is not None:
        # A paired portrait follows its own identity-verified face, even when
        # the pose estimator's head points are absent or belong to a neighbour.
        if (not isinstance(face_box, (list, tuple)) or len(face_box) != 4
                or any(type(v) not in (int, float) or not math.isfinite(v) for v in face_box)):
            return None
        x, y, w, h = face_box
        if w <= 0 or h <= 0:
            return None
        region = ((x-left)*width/(right-left), (y-top)*height/(bottom-top),
                  (x+w-left)*width/(right-left), (y+h-top)*height/(bottom-top))
        return region, region
    if not isinstance(points, (list, tuple)):
        return None
    head = []
    for point in points[:5]:
        if not isinstance(point, (list, tuple)) or len(point) != 2:
            continue
        x, y = point
        if (all(type(v) in (int, float) and math.isfinite(v) and v >= 0 for v in point)
                and left <= x < right and top <= y < bottom):
            head.append(((x-left)*width/(right-left), (y-top)*height/(bottom-top)))
    if not head:
        return None
    xs, ys = zip(*head)
    # Landmarks describe facial features, not the skull/hair outline.
    clearance = max(4., .6*max(max(xs)-min(xs), max(ys)-min(ys)), .08*min(size))
    return ((max(0., min(xs)-clearance), max(0., min(ys)-clearance),
             min(width, max(xs)+clearance), min(height, max(ys)+clearance)),
            (min(xs), min(ys), max(xs), max(ys)))


def _origin(preferred, length, maximum, protected=None):
    if protected is not None:
        low, high = protected
        if high-low <= length:
            preferred = max(high-length, min(preferred, low))
        else:
            preferred = (low+high-length)/2
    return max(0, min(round(preferred), maximum-length))


def person_bounds(size, geometry, ratio, *, face_box=None):
    width, height = size
    if ratio is None:
        return [0, 0, width, height]
    crop_width, crop_height = aspect_size(width, height, ratio)
    head = _head(size, geometry, face_box)
    center = (head[1][0]+head[1][2])/2 if head else width/2
    left, top = _origin(center-crop_width/2, crop_width, width), 0
    # Sacrifice clearance before measured features when the whole head cannot fit.
    for region in head or ():
        left = _origin(left, crop_width, width, (region[0], region[2]))
        top = _origin(top, crop_height, height, (region[1], region[3]))
    return [left, top, left+crop_width, top+crop_height]


def head_framing(size, geometry, bounds, *, face_box=None):
    """Keep the head in the middle third horizontally; preserve natural height.

    Use the actual feasible crop, including source-edge clamping and null ratio.
    Missing head evidence cannot establish that a person portrait is centred.
    """
    head = _head(size, geometry, face_box)
    if head is None:
        return dict(fallback=True, reason='head_unavailable', horizontal_offset=None)
    left, top, right, bottom = bounds
    x1, y1, x2, y2 = head[1]
    offset = abs((x1+x2)/2-(left+right)/2)/(right-left)
    contained = left <= x1 <= x2 <= right and top <= y1 <= y2 <= bottom
    reason = 'head_outside_crop' if not contained else 'head_off_center' if offset > 1/6 else None
    return dict(fallback=reason is not None, reason=reason, horizontal_offset=offset)


def fallback(metadata):
    """Face portraits remain primary; unmeasured person framing is a reserve."""
    if metadata.get('selection_category') == 'face+pose' or metadata.get('portrait_kind') == 'person':
        return bool(metadata.get('head_framing', {}).get('fallback', True))
    return False

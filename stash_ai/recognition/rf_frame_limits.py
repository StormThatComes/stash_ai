"""One limit for full-frame RF mask-first proposals and recovery trials."""

PIXEL_BUDGET = 32 * 1024**2


def capacity(size):
    return PIXEL_BUDGET // max(1, size[0] * size[1])


def bypass(size, count, limit):
    slots = capacity(size)
    if count <= limit and limit <= slots:
        return None
    reason = 'both_limits' if count > limit and limit > slots else (
        'instance_limit' if count > limit else 'pixel_limit')
    return dict(reason=reason, configured_instances=limit, capacity=slots,
                boxes=count, frame_pixels=size[0] * size[1])

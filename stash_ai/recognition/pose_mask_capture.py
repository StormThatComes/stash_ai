"""Bounded, frame-local mask diagnostics; inactive during ordinary recognition."""
from contextlib import contextmanager
from contextvars import ContextVar


MAX_BYTES = 16 * 1024 * 1024
_CURRENT = ContextVar('pose_mask_capture', default=None)


class FrameMasks:
    def __init__(self, image):
        self.image = image
        self.people = {}
        self.attempts = {}
        self.bytes = 0

    def save(self, record, stage, mask):
        import numpy as np
        key = id(record)
        size = (mask.size + 7) // 8
        stages = self.stages(record)
        released = (sum(len(data) for _, data in stages.values()) if stage == 'raw'
                    else len(stages.get(stage, (None, b''))[1]))
        if self.bytes - released + size > MAX_BYTES:
            raise ValueError('Detection audit masks exceed 16 MiB; use --mask-view off.')
        # Pack before retaining: full-frame boolean arrays otherwise multiply
        # peak RAM by the number of people and stages. No GPU tensors survive.
        packed = np.packbits(mask, axis=None).tobytes()
        # A retry can reuse a person index and later be discarded.
        if stage == 'raw':
            self.people.pop(key, None)
        _, stages = self.people.setdefault(key, (record, {}))
        stages[stage] = (mask.shape, packed)
        self.bytes += len(packed) - released

    def history(self, record):
        return self.attempts.setdefault(id(record), [])

    def stages(self, record):
        entry = self.people.get(id(record))
        return entry[1] if entry is not None else {}

    def mask(self, record, stage):
        import numpy as np
        item = self.stages(record).get(stage)
        if item is None:
            return None
        shape, packed = item
        return np.unpackbits(np.frombuffer(packed, dtype=np.uint8),
                             count=shape[0] * shape[1]).reshape(shape).astype(bool)


@contextmanager
def capture_masks(image, *, enabled=True):
    capture = FrameMasks(image) if enabled else None
    token = _CURRENT.set(capture)
    try:
        yield capture
    finally:
        _CURRENT.reset(token)
        if capture is not None:
            capture.people.clear()
            capture.attempts.clear()
            capture.bytes = 0
            capture.image = None


def mask_history(image, record):
    capture = _CURRENT.get()
    return capture.history(record) if capture is not None and capture.image is image else None


def mask_observer(image, record):
    capture = _CURRENT.get()
    if capture is None or capture.image is not image:
        return None
    return lambda stage, mask: capture.save(record, stage, mask)

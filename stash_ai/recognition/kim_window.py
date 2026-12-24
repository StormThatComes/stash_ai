"""Cross-cue body Kim measurements. The owner alone invokes the estimator."""
from . import kim_blur
from .profiling import pipeline_count

# RGB, float weights, padding and a small allowance for the descriptor.
REQUEST_BYTES = 7 * kim_blur.MAX_SIDE**2 + 4096


def window(config, model):
    ex = config.data['execution']
    step = ex['kim_batch_size']
    if (step <= 1 or not config.data['sapiensid']['collection'].get('measure_kim_blur')
            or not isinstance(getattr(model, 'kim_blur', None), kim_blur.Estimator)):
        return 1
    return min(16, 4 * step)


def measurements(config, model, stage, frames, masks):
    """Preserve even unavailable entries and empty cues without changing order."""
    from .body_collection import _kim_input
    if len(frames) < 2 or window(config, model) <= 1 or stage.limit < 4 * REQUEST_BYTES:
        return [None] * len(frames)
    jobs = ((frame[3], (index, person)) for index, frame in enumerate(frames) for person in frame[7])
    results = [[] for _ in frames]
    limit = min(64, stage.limit // (4 * REQUEST_BYTES))
    pending = []

    def prepare(image, job):
        index, person = job
        return index, _kim_input(kim_blur._Prepare, image, person, config, masks[index])

    def flush():
        if pending:
            values = model.kim_blur.measure_many([request for _, request in pending])
            for (index, _), value in zip(pending, values, strict=True):
                results[index].append(value)
            pending.clear()

    from contextlib import closing
    with closing(stage.ordered_frames(prepare, jobs, extra=REQUEST_BYTES)) as stream:
        for item in stream:
            pending.append(item)
            if len(pending) >= limit:
                flush()
        flush()
    pipeline_count('kim_body_windows')
    pipeline_count('kim_body_window_cues', len(frames))
    return results

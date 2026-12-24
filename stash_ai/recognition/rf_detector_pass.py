"""Optional first pass over sparse body cues, reusing the normal raw detector cache."""
from stash_ai.runtime import shutdown
from stash_ai.runtime.cleanup import cleanup, closing

from . import gpu_memory, inference_cache
from .body_observations import enabled
from .cached_pose import detections
from .profiling import pipeline_count, pipeline_timing
from .progress import work
from .resident_models import Stage


def _batches(source, indices, maximum, limit, consume):
    """Own only the pending copies. Oversized frames go straight to the detector."""
    pending = []
    size = 0

    def flush():
        nonlocal size
        if pending:
            try:
                consume(pending)
            finally:
                cleanup([image.close for image in pending])
                pending.clear()
                size = 0

    try:
        with closing(source.frames_indices(indices), name='close RF detector input') as frames:
            for _, _, image in frames:
                with image:
                    charge = image.width * image.height * 3 + 4096
                    if pending and (size + charge > limit or pending[0].size != image.size):
                        flush()
                    if charge > limit:
                        consume([image])
                    else:
                        pending.append(image.copy())
                        size += charge
                        if len(pending) >= maximum:
                            flush()
            flush()
    finally:
        cleanup([image.close for image in pending])


def prime(model, config, source, missing):
    ex = config.data['execution']
    pose = config.data['sapiensid']['pose']
    store = inference_cache.current()
    if not (missing and ex.get('rf_detector_prepass') and ex['gpu_model_policy'] == 'sequential'
            and enabled(config) and pose['detector'] == 'rfdetr_xl' and pose['backend'] != 'rtmo'
            and isinstance(getattr(model, 'pose', None), Stage)
            and callable(getattr(model, '_predict_pose_raw', None))
            and callable(getattr(source, 'frames_indices', None)) and store is not None):
        return
    # A tiny stage quota would evict the start of the scene before geometry.
    # This is an estimate only. A later eviction still uses normal lazy inference.
    if store._quota('person_detection') < len(missing) * (1024 + 32 * pose['max_people_per_frame']):
        pipeline_count('rf_detector_prepass_skipped_capacity')
        return
    model._owner()
    shutdown.require_idle()
    started = False

    def predict(images):
        nonlocal started
        if not started:
            # Backfill can leave models from the preceding scene resident.
            # Do not disturb them when every box is already cached.
            refiner = getattr(getattr(model, 'pose_refiner', None), 'model', None)
            others = [stage for stage in (refiner, getattr(model, 'encoder', None))
                      if isinstance(stage, Stage) and stage.model is not None]
            kim = getattr(model, 'kim_blur', None)
            if getattr(kim, 'model', None) is not None:
                others.append(kim)
            if others:
                shutdown.require_idle()
                cleanup([stage.close for stage in others])
                gpu_memory.reclaim()
            started = True
        pipeline_count('rf_detector_prepass_misses', len(images))
        return model._predict_pose_raw(images)

    def release():
        if model.pose.model is not None:
            with pipeline_timing('rf_detector_prepass_release'):
                model.pose.close()
                gpu_memory.reclaim()

    with pipeline_timing('rf_detector_prepass'), work('Detect body boxes', len(missing), unit='cue') as progress:
        def consume(images):
            # Identical keys and validation to SapiensIDFaces._predict_pose.
            # No masks, prompt decisions, or temporal context are committed here.
            detections(model, images, predict)
            pipeline_count('rf_detector_prepass_frames', len(images))
            for _ in images:
                progress.advance()

        try:
            _batches(source, sorted(missing), pose['batch_size'], ex['scan_queue_bytes'] // 4, consume)
        finally:
            cleanup([('release first-pass RF detector', lambda: shutdown.release(model.pose, release))])

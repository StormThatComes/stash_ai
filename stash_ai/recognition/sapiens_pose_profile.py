"""Bounded Sapiens Pose diagnostics for recognition run --profile-json."""

from collections import deque
from time import perf_counter

WINDOW_CUES = 20
KEEP_EACH_END = 16
# Innermost timers first. RF rotations and neighbours are nested inside the
# first-pass timer. All model calls run on the coordinator thread.
PASSES = (
    ('pmpose_masked_second_pass', 'masked_second_pass'),
    ('rf_rotation_predict', 'rotations'),
    ('rf_temporal_window', 'neighbours'),
    ('pose_neighbour_context', 'neighbours'),
    ('pose_collision_retry', 'collision_recovery'),
    ('rf_mask_first', 'first_pass'),
    ('pmpose_first_pass', 'first_pass'),
    ('pose_estimation', 'first_pass'),
)
TIMERS = (
    'rf_retry_isolated', 'rf_retry_contact', 'rf_retry_targeted_contact',
    'rf_targeted_extract', 'rf_targeted_match', 'pixel_wait/body_quality',
    'body_quality_cue_masks', 'body_quality_masks', 'body_quality_prepare',
    'body_quality_detail', 'body_quality_edges', 'body_quality_portrait', 'body_quality_signature',
    'frame_materialize', 'person_detection', 'pose_estimation', 'rf_mask_extraction',
    'rf_rotation_predict', 'rf_keypoint_verification', 'rf_fallback_sam', 'rf_temporal_window',
    'pose_neighbour_context', 'pose_collision_retry', 'pmpose_masked_second_pass', 'sapiens_pose_forward',
    'sapiens_pose_select_maps', 'sapiens_pose_mask_padding', 'sapiens_pose_readback',
    'pmpose_forward_host','pmpose_validation_submit','pmpose_validation_readback',
    'rf_seg_total','rf_seg_prepare','rf_seg_forward','rf_seg_postprocess',
    'sam_image_prepare','sam_image_embedding','sam_mask_prediction','sam_mask_readback','sam_mask_postprocess',
    'pixel_result_wait', 'kim_blur', 'body_embedding', 'resident_model_load', 'body_sqlite_checkpoint',
)
COUNTERS = (
    *(f'rf_retry_{kind}_{field}' for kind in ('isolated','contact','targeted_contact')
      for field in ('eligible','jobs','matched')),
    'sapiens_pose_source_frames', 'sapiens_pose_detected_boxes', 'sapiens_pose_requested_crops',
    'sapiens_pose_oom_retries', 'cuda_oom_retries', 'inference_person_detection_hits',
    'inference_person_detection_misses', 'inference_pose_hits', 'inference_pose_misses',
    'inference_raw_sapiens_box_hits', 'inference_raw_sapiens_box_misses',
    'refinement_retry_jobs_rf_local', 'refinement_retry_jobs_rf_rotation',
    'refinement_retry_jobs_rf_neighbours', 'refinement_retry_jobs_rf_sam',
    'refinement_retry_jobs_masked_pose', 'rf_rotation_selected_people',
    'rf_rotation_wide_only','rf_rotation_limbs_only_people',
)
GAUGES = ('nvml_device_used_bytes', 'windows_dedicated_gpu_bytes', 'torch_allocated_bytes',
          'torch_reserved_bytes', 'rss_bytes')


def settings(config):
    """Report only validated scheduling and retry controls, never model paths or source IDs."""
    from .mask_usage import applications

    pose = config.data['sapiensid']['pose']
    mask, execution = pose['refinement'], config.data['execution']
    result = dict(variant=pose['sapiens_variant'], precision=execution['sapiens_precision'],
                  detector_frame_batch_size=pose['batch_size'], sam_frame_batch_size=execution['sam_frame_batch_size'],
                  checkpoint_cues=execution['checkpoint_cues'], model_policy=execution['gpu_model_policy'],
                  inference_cache_enabled=bool(execution['inference_cache_bytes']))
    if mask['enabled']:
        result['mask'] = dict(backend=mask['backend'], mode=mask['mode'],
                              pose_refinement=applications(mask, generic=True)['pose_refinement'])
        keys = ('rf_mask_first', 'rf_rotation', 'rf_min_joints', 'rf_local_retry', 'rf_temporal_limbs',
                'rf_keypoint_check', 'rf_sam_fallback', 'min_keypoint_score', 'min_presence', 'min_visibility',
                'recover_prompt_points', 'bidirectional_prompts')
        result['mask'].update({key: mask[key] for key in keys if key in mask})
    return result


def _ratio(value, total):
    return round(value / total, 6) if total else None


def _metrics(counts, limit):
    frames = counts['sapiens_pose_source_frames']
    calls = counts['sapiens_pose_batches']
    crops = counts['sapiens_pose_people']
    return dict(
        mean_detected_boxes_per_frame=_ratio(counts['sapiens_pose_detected_boxes'], frames),
        mean_requested_crops_per_frame=_ratio(counts['sapiens_pose_requested_crops'], frames),
        mean_processed_crops_per_frame=_ratio(crops, frames),
        mean_model_calls_per_frame=_ratio(calls, frames),
        mean_crops_per_model_call=_ratio(crops, calls),
        batch_fill_ratio=_ratio(crops, calls * limit),
        partial_batch_calls=calls - counts[f'sapiens_pose_batch_{limit}'],
    )


class PoseProfile:
    def __init__(self, state, limit):
        self.state, self.limit = state, limit
        self.bins = tuple(f'sapiens_pose_batch_{size}' for size in range(1, limit + 1))
        self.by_pass = {}
        self.collection = self.window_count = 0
        self.first, self.latest = [], deque(maxlen=KEEP_EACH_END)
        self.peaks = None

    def batch(self, crops, effective_limit, active):
        """One successful physical forward, after cache lookups and OOM splitting."""
        phase = next((name for timer, name in PASSES if timer in active), 'other')
        row = self.by_pass.setdefault(phase, dict(model_calls=0, processed_crops=0, partial_batch_calls=0,
                                                  min_effective_batch_limit=self.limit))
        row['model_calls'] += 1
        row['processed_crops'] += crops
        row['partial_batch_calls'] += int(crops < self.limit)
        row['min_effective_batch_limit'] = min(row['min_effective_batch_limit'], effective_limit)
        if effective_limit < self.limit and crops == effective_limit:
            row['full_calls_at_reduced_limit'] = row.get('full_calls_at_reduced_limit', 0) + 1

    def observe(self, gauges):
        # Reuse the file sampler. Never query the GPU or synchronise at a cue boundary.
        with self.state.lock:
            if self.peaks is not None:
                for key in GAUGES:
                    if key in gauges:
                        self.peaks[key] = max(self.peaks.get(key, 0), gauges[key])

    def _snapshot(self, *, end=False):
        with self.state.lock:
            counts = {key: self.state.counts.get(key, 0) for key in (*COUNTERS, *self.bins)}
            seconds = {key: self.state.stages[key]['seconds'] for key in TIMERS if key in self.state.stages}
            peaks, self.peaks = self.peaks, None if end else {}
        return perf_counter(), counts, seconds, peaks

    def start_collection(self, total):
        self.collection += 1
        self.total, self.completed, self.previous = total, 0, 0
        self.baseline = self._snapshot()

    def advance(self, *, queued):
        self.completed += 1
        # Do not split a pending detector batch to obtain a sample. Include
        # the final encoder drain and database commit in the last interval.
        if not queued and self.completed < self.total and self.completed - self.previous >= WINDOW_CUES:
            self._window()

    def end_collection(self):
        self._window(end=True)

    def _window(self, *, end=False):
        now, current, seconds, peaks = self._snapshot(end=end)
        start, before, earlier, _ = self.baseline
        self.baseline = now, current, seconds, None
        counts = {key: current[key] - before[key] for key in current}
        cues = self.completed - self.previous
        if not cues and not any(counts.values()):
            return
        self._totals(counts)
        elapsed = now - start
        row = dict(collection=self.collection, progress_before=self.previous, progress_after=self.completed,
                   elapsed_s=round(elapsed, 6), cues_per_second=_ratio(cues, elapsed),
                   counts={key: value for key, value in counts.items() if value or key in self.bins},
                   stage_seconds={key: round(value - earlier.get(key, 0), 6) for key, value in seconds.items()
                                  if value > earlier.get(key, 0)},
                   **_metrics(counts, self.limit))
        if end and self.completed < self.total:
            row['incomplete'] = True
        if peaks:
            row['peak'] = peaks
        self.previous = self.completed
        self.window_count += 1
        if len(self.first) < KEEP_EACH_END:
            self.first.append(row)
        else:
            self.latest.append(row)

    def _totals(self, counts):
        # Use the existing histogram as the single source of completed work.
        # An interrupted retry must not leave the totals and bins inconsistent.
        counts['sapiens_pose_batches'] = sum(counts[key] for key in self.bins)
        counts['sapiens_pose_people'] = sum(size * counts[key] for size, key in enumerate(self.bins, 1))

    def report(self, counts):
        for key in (*self.bins, 'sapiens_pose_source_frames', 'sapiens_pose_detected_boxes',
                    'sapiens_pose_requested_crops', 'sapiens_pose_oom_retries'):
            counts.setdefault(key, 0)
        self._totals(counts)
        result = dict(configured_batch_size=self.limit, **_metrics(counts, self.limit),
                      by_pass=self.by_pass)
        if self.collection:
            result.update(window_target_cues=WINDOW_CUES, collection_windows=self.first + list(self.latest),
                          omitted_windows=self.window_count - len(self.first) - len(self.latest))
        return result

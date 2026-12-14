# Pose profile interpretation

With pipeline history enabled and execution.gpu.profile_every_n_batches set to 20, compare each CUDA stage's samples with expected_samples. Outstanding and dropped events are reported globally. mean_sample_seconds describes completed samples only. PMPose forward and validation reduction are CUDA intervals. pmpose_forward_host and pmpose_validation_submit measure host calls. pmpose_validation_readback includes waiting for queued work.

rf_rotation_tested_N and rf_rotation_selected_N count evaluated and winning rolls in degrees. rf_rotation_limb_source_N counts individual limb overrides. rf_rotation_limbs_only_people counts people retaining the original orientation. rf_rotation_wide_only excludes candidates with another trigger.

Use elapsed command time for throughput comparisons. RF scalar and batch calls share rf_seg_total, with prepare, forward and postprocess nested inside it. SAM image and mask work have separate timers. Never add nested or concurrent intervals to estimate wall time.

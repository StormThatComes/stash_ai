# Controlled recognition runs

Use an isolated test instance and private copy of the v2 configuration with PMPose, RF mask-first, a supported CUDA device and the execution profile. Recognition run can publish changes to the configured Stash server. The helper itself only writes local trial policies and compares local results.

1. Run `python -m benchmarks.recognition_ab prepare facial_recognition.yml`. It keeps relative model paths, embeds the execution settings, assigns separate database/output paths and refuses existing trial paths.
2. Run the same ordered scenes and cache conditions for each generated policy, passing it to recognition run with --face-config and a sibling --profile-json with the same stem. Keep Builder labels aligned. Save each fragmentation ZIP beside the profile with the same stem.
3. Run `python -m benchmarks.recognition_ab compare .`. The control uses adaptive rotation, fused flip, FP32 and one scene per sequential window. Each variant changes one of those controls. Every trial samples CUDA every 20 batches.
4. Compare whole-command time, device-wide peak VRAM, completed GPU samples, rotation jobs, measured joints, Kim coverage, rejected bodies, contact conflicts, extra fragments and split controls. Inspect poses and identity changes manually. A higher joint count alone cannot establish accuracy. Missing VRAM or CUDA telemetry stays unknown.

Compare separate repetitions in fresh directories. Do not mix cold and warm runs or use profiles from different source revisions.

# Controlled recognition runs

Use an isolated test instance and private copy of the v2 configuration with PMPose, RF mask-first, a supported CUDA device and the execution profile. Recognition run can publish changes to the configured Stash server. The helper itself only writes local trial policies and compares local results.

1. Run `python -m benchmarks.recognition_ab prepare facial_recognition.yml`. It keeps relative model paths, embeds the execution settings, assigns separate database/output paths and refuses existing trial paths.
2. Run the same ordered scenes and cache conditions for each generated policy, passing it to recognition run with --face-config and a sibling --profile-json with the same stem. Keep Builder labels aligned. Save each fragmentation ZIP beside the profile with the same stem.
3. Run `python -m benchmarks.recognition_ab compare .`. The control uses adaptive rotation, fused flip, FP32 and one scene per sequential window. Each variant changes one of those controls. Every trial samples CUDA every 20 batches.
4. Compare whole-command time, device-wide peak VRAM, completed GPU samples, rotation jobs, measured joints, Kim coverage, rejected bodies, contact conflicts, extra fragments and split controls. Inspect poses and identity changes manually. A higher joint count alone cannot establish accuracy. Missing VRAM or CUDA telemetry stays unknown.

Compare separate repetitions in fresh directories. Do not mix cold and warm runs or use profiles from different source revisions.

## Detector and batching matrix

Use one code revision and the same scene selection throughout. Generate the five
isolated policies next to your private seed file.

```sh
python -m benchmarks.recognition_ab prepare facial_recognition.yml --matrix
```

All trials use RF-DETR XL, PMPose H, FP32, fused flip, RF mask-first and
sequential GPU execution. The threshold is for person detection.

| Trial | Threshold | RF rotation | Scenes per window |
| --- | --- | --- | --- |
| A | 0.55 | adaptive | 1 |
| E | 0.55 | adaptive | 2 |
| B | 0.50 | adaptive | 1 |
| C | 0.55 | targeted | 1 |
| D | 0.50 | targeted | 1 |

Start with A and E. Use a fresh database and cache for each cold run. Export
the Builder ZIP immediately after that run. Repeat with the same policy and
storage for the warm measurement, then export again. Use the same ordered
scenes, rescan flags and labels. Save the two profiles as
`recognition_ab_A.cold.json` and `recognition_ab_A.warm.json` with sibling
`.cold.zip` and `.warm.zip` reviews. Follow the same convention for E through D.
The suffix records which cache condition you prepared. Check the stage hit
rates and rebuild modes to verify how much work each run actually reused.

```sh
python -m benchmarks.recognition_ab --controls before.zip compare . --batch-only
python -m benchmarks.recognition_ab --controls before.zip compare . --matrix
```

Run the second comparison after collecting B, C and D. Omit
`--controls before.zip` to freeze labels from cold A. Profiles must come from
the same successful run as the corresponding ZIP. The opaque run key prevents
using a warm export for a cold profile or repeating a run. Keep both files
from each measurement. Older profiles without this key still work in the
original four-way comparison.

The comparison uses unique timestamped observations and compares the
partition of assignments, allowing a consistent ID rename. It reports joins,
splits, lost and gained assignments, changes in decision or face linkage and
ambiguous locations. An incomplete or different A/E result, including a
cold/warm discrepancy within either control, returns exit code 1. Review
frozen split outcomes, Builder exclusions and positive examples (when the
Builder controls module is present), covered cues and fragmentation before
interpreting the detector comparisons. Stable assignments alone do not prove
that a particular label is correct.

The output includes RAM and VRAM peaks, model load durations, rebuild and
inference counters. Disk cache misses distinguish absent keys, bad checksums
and failed decoding. An absent key alone cannot distinguish a new input from
an earlier eviction. Eviction counters separate stage quotas from global
capacity and RAM reservations. Checkpoint rejection counters identify the
failed validation step. These counters contain no cache keys or exception text.

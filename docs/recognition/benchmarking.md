# Measuring recognition identity rebuild

[Documentation index](../README.md) · [Recognition workflow](../facial-recognition.md)

Rebuild consumes retained embeddings. Its benchmark does not load recognition
models, fetch media, contact Stash or publish assignments. GPU inactivity during
this stage is expected. The serial default remains `rebuild_workers: 1`.

Start with a representative selection and the same facial configuration used by
the run. The local benchmark opens the source SQLite read-only, takes a consistent
snapshot, and closes the source before measuring. It copies recognition evidence
and historical labels in the selected scope/namespace into RAM; it does not read
JPEG crops, portrait images, quality BLOBs or run history. Every worker-budget
trial starts from the same private snapshot. Disk replay checkpoints are disabled
for this command, regardless of the configuration.

```powershell
python -m benchmarks.benchmark_recognition_retained --config facial_recognition.yml --scene-id 100 101 102 --workers 1 8 16 20 --repeats 3 > rebuild-baseline.json
```

Use `--all-scenes` instead of `--scene-id` for the full retained library. Choose
`--database` to override the configured source, and `--scope` if the namespace is
present in multiple Stash scopes. `--namespace` is an explicit override for older
retained evidence; normally the recognizer namespace comes from the configuration.
An explicitly selected scene needs a complete current scan. Reusing a verified
older scan during recognition makes it current. All-scenes mode skips scenes
whose current scan is incomplete and reports the count. The snapshot preserves
these selections, and its input hash includes remembered scan heads.

The snapshot retains historical references needed for stable identity binding,
including observations outside the selected scenes. This preserves the real
rebuild's input semantics. RAM can therefore exceed just the selected embeddings,
and several RAM database copies coexist during a trial. Snapshot time is reported
separately from cold/cached rebuild wall time. No disk-backed working cache is
created. The JSON output itself is a report that the shell can save to a file.

Output contains input/configuration/selection hashes, counts, dimensions,
environment, effective worker/native limits, cold and cached timings, process
CPU seconds and semantic-output hashes. It omits scene/person IDs, URLs,
installation IDs, embeddings and SQL. Nothing is uploaded. Treat hashes and
workload counts as local diagnostics and review any report before sharing it.

Memory uses a 50 ms process-RSS sampler. `sampled_peak_bytes` can miss shorter
peaks and includes the interpreter, source snapshot and private trial/replay.
`rss_after_bytes` is current end-of-trial RSS, not a peak or retained-buffer cap.
Compare trials in the same process/interpreter and report the sampling method.

## Interpreting CPU diagnostics

The console's CPU section shows active/configured workers, computed/retired
blocks, admitted queue bytes, coordinator wait reason and strict scenes applied.
Workers update only lock-protected execution counters. The coordinator owns all
console updates. Computed blocks never advance the scene bar or its ETA.

With `profile_rebuild: true`, `rebuild_profile.cpu` includes:

- `completed_blocks`, `failed_blocks`, `active_workers`, `pending_blocks` and
  `retired_blocks`. Legacy `applied_blocks` also means retired numerical blocks;
  it does not mean identity decisions or a committed durable rebuild.
- `strict_scenes_applied`, counting completed strict replay scenes. Checkpoint
  reuse and final durable publication are separate stages.
- Bounded `fallbacks` for disabled parallelism, small catalogues/single shards,
  unsupported layouts, mixed dimensions and admission limits. A fallback does
  not suppress the original retained-evidence validation error.
- `preparation` time for vectors and packed matrices; profile counters distinguish
  `repacked_bytes` and `reused_packed_bytes`.
- `records`, separating computed, consumed and discarded score rows, evidence
  rows and constituent proofs. Consumed means delivered to the canonical
  numerical consumer, not an accepted identity. An early exit can leave valid
  speculative answers unused.

Worker wall seconds are summed task durations. Worker-thread CPU excludes native
helper threads. Neither metric is elapsed run time, CPU utilization or ETA.
Preparation and other stage timers can nest; do not sum them as disjoint shares.

Measure a baseline now and repeat representative small, merge-heavy and full
selections after major CPU changes. For AuraFace, prioritize 512-dimensional
workloads. Compare 1/8/16/20 workers with native limits recorded in the report;
the largest count is not presumed fastest. Different hashes between budgets are
a correctness failure: the command exits unsuccessfully.

The synthetic `benchmark_recognition_parallel` remains useful for offline smoke
tests, but its orthogonal repeated identities do not predict a real 9,000-scene
library. Representative 24-core measurements and a measured tuning/default
recommendation remain tracked in #856.

### Crowded VTT pairs

Run `python -m benchmarks.benchmark_crowded_vtt --config facial_recognition.yml --labels pairs.json --cuda-profile`
against Stash using its usual connection settings. Each profile scans the same complete VTT scenes into a disposable
database and rebuilds identities locally. The profiles are unmasked PMPose, SAM on overlapping boxes, and SAM with
foreground SapiensID crops. The benchmark needs the models on the machine performing the scan. CUDA profiling is
optional and reports summed CUDA activity time separately from scan wall time.

Labels map scene and zero-based cue to every visible performer and their torso centre in original VTT pixels.
Mark separate clear cues as references for the same performer. For example:

```json
{"42":{"0":[{"truth":"A","point":[90,120],"reference":true}],
       "2":[{"truth":"B","point":[160,120],"reference":true}],
       "8":[{"truth":"A","point":[100,120]},{"truth":"B","point":[145,118]}]}}
```

The report counts two correctly retained IDs, missing and duplicate poses, and joins to the partner.
A tie in torso alignment abstains. Include both performers before and after a crossing.

Compare encoder batches on the same labelled VTT selection and GPU using
`python -m benchmarks.benchmark_crowded_vtt --config facial_recognition.yml --labels pairs.json --body-batches 1 2 4`.
Each batch starts with a separate temporary database and retains the configured pose backend.
Compare cue throughput, embedded bodies per second, peak PyTorch CUDA allocation and the labelled assignment results.

### Compare recognition through a crowded VTT contact

In a JSON file, label each visible person's torso in the original VTT cue
pixels. Use the same truth label for that person across cues and scenes.
Choose clean, face-visible reference cues for both performers. A wrist label
is optional and uses the person's anatomical left or right.

```json
{
  "123": {
    "120": [{"truth":"A","point":[90,75],"reference":true},{"truth":"B","point":[160,85],"reference":true}],
    "121": [{"truth":"A","point":[110,78],"wrists":{"right":[152,86]}},{"truth":"B","point":[142,83]}],
    "122": [{"truth":"A","point":[87,82]},{"truth":"B","point":[176,85]}]
  }
}
```

Run the comparison from the repository root with Stash credentials and an
enabled SapiensID collection/identity configuration. The example measures GPU
activity on CUDA. On CPU omit `--cuda-profile`.

```shell
python -m benchmarks.benchmark_crowded_vtt --config facial_recognition.yml --labels contact-labels.json --compare-contact --cuda-profile
```

The variants use RF-DETR-XL with ViTPose++, RF-DETR-XL with masked
PMPose, and two variants with an additional full-frame RTMO-S pass (box or torso-aware NMS) on
unresolved face/pose counts, overlapping boxes or temporal two-person
evidence. RTMO's pinned COCO17 ONNX model downloads into the configured model
directory if missing-model downloads are enabled. All variants scan the
complete selected scenes, check their cue pixels and timings against the
first run, rebuild identities using private databases, then score only the
labelled cues. A reference ID comes from the matched torso’s accepted strict face
anchor. A missing face reference is counted explicitly. No Stash memberships are published. Compare missing/duplicate
poses, partner false joins, both correct, anchored query recovery, retry count,
and CUDA activity seconds per 1000 cues. A missing reference is reported
separately. Run the experiment again on the same file to compare future changes.

The contact comparison also runs RTMO with torso-aware suppression on the
same ONNX outputs. The original RTMO variant uses box NMS. Both check that
each previously associated face still belongs to the same physical torso.
The report includes future-context retry attempts per 1000 scanned cues and
the number of cues that yielded recovered bodies, including bracketed empty
cues. These retries use the neighbouring retained VTT pixels and timestamps.

### Optional paired KPR retrieval

Install the [upstream KPR project](https://github.com/VlSomers/keypoint_promptable_reidentification/tree/e3e6ee2ffb74fd86a39518ce9a25ff91fbd973fa)
and its dependencies in its own Python 3.10 environment. Pass that interpreter
via --kpr-python. Recognition runs in the normal stash_ai environment. Use the trained Occluded
PoseTrack checkpoint and matching YAML. Pass both local paths explicitly.

```shell
python -m benchmarks.benchmark_crowded_vtt --config facial_recognition.yml --labels contact-labels.json --compare-contact --kpr-python /opt/kpr/bin/python --kpr-config /models/kpr/kpr_occ_posetrack_test.yaml --kpr-weights /models/kpr/kpr_occ_pt_IN_82.34_92.33_42323828.pth.tar
```

Mark clean reference cues for at least two performers. The paired retrieval
experiment uses the RF-DETR/ViTPose boxes, identical verified VTT pixels and
the same labelled references for both encoders. KPR takes crop-relative
positive joints and visible negative joints of other detected people.
SapiensID uses its retained body embedding. Each query ranks the enrolled
performers by mean distance to their references, excluding its own cue and
identical crops. The output counts correct, partner, foreign and tied or
unscorable retrievals plus missing inputs. Wrist annotations give a separate
breakdown for poses with a predicted wrist closer to the partner's labelled
wrist. This closed-set ranking measures the encoder signal separately from
the end-to-end identity assignments. The optional model only runs in the
benchmark and its working files use the configured benchmark directory.

The `rfdetr-vitpose-rtmo-missing` profile only retries missing people with two face or
temporal torso cues. `delta_from_vitpose` reports the change in correct pairs,
partner joins, missing/duplicate poses and time per 1,000 cues.

The optional paired KPR report also removes the query's true identity from the
reference gallery. Each model calibrates its distance cutoff at the same target
false-accept rate (1%) using absent probes from other labelled scenes. It reports
actual held-out false accepts, correctly recovered known queries and abstentions.
Include at least two scenes with competing references. A single scene reports
missing calibration. These retrieval results do not change production assignments.

### Fragmentation at library scale

Run the retained assignment pipeline for increasing scene counts with:

```sh
python -m benchmarks.benchmark_fragment_pipeline --config facial_recognition.yml --scenes 32 128 1000 10000
```

Each scene defaults to 300 VTT cues with two detected people and two face
records in seven of every ten cues. The fixture varies sampling intervals,
view, outfit and recurring actors. Rear face detections have no usable face
embedding. Both full and incremental runs use the configured work directory,
disk and memory budgets. At 10,000 scenes body vectors alone occupy about
64 GiB. The benchmark releases each temporary database before the next run.

Each JSON line reports local planning and global reconciliation time, sampled
coordinator RSS, SQLite reads, available process I/O counters, solver trials
and the physical assignment partition. Compare the incremental result before
and after revalidating the complete selection against the cold partition.
A small smoke run can use `--scenes 2 --cues 10 --batch 1 --solver-trials 2`.

## Shareable CLI profiles

Append `--profile-json FILE` to an existing recognition run or merge solver command.
Choose a new file under the database directory, the configured work directory, or
`storage.output_directory`. The switch also works with console progress off.

```powershell
python stash_ai.py recognition run --scene-id 123 --profile-json recognition-profile.json
python stash_ai.py recognition report-merge --solve --performer-set 900,901 --solver-cpus 16 --solver-trials 4 --profile-json solver-profile.json
```

In the JSON, start with `stages.Command` for elapsed time and the peak across
the process tree. Each stage has its call count, errors and total, mean, minimum
and maximum wall time in seconds. Timings include nested work and asynchronous
GPU dispatch. Summing parallel or nested stages can exceed command duration.
`thread/` identifies instrumented background threads. `solver_worker_stages`
combines fresh trial results across spawned processes, weighted by call count.
The worker peak is the largest individual worker-tree sample. A resumed solver
reports work performed during that invocation.

| Field | How to interpret it |
| --- | --- |
| `usage.cpu_seconds`, `read_bytes`, `write_bytes` | OS process-tree counter deltas during each major phase. Linux reports storage-layer bytes. Windows reports process I/O transfers, which can include network and device I/O. |
| `peak.rss_bytes` | Sum of resident memory for the sampled processes. Shared pages can count in several processes. |
| `peak.database_file_bytes`, `scratch_file_bytes`, `tracked_file_bytes` | Observed file lengths. The database includes SQLite sidecars. The coordinator checks its private scratch tree at most every two seconds and omits incomplete walks. Exact disk-budget scans also contribute the measured size of tracked database, cache and scratch files. |
| `peak.windows_dedicated_gpu_bytes`, `nvml_compute_process_bytes` | Dedicated GPU memory for the process tree from Windows performance counters and compute-process memory on NVIDIA drivers that expose it. |
| `peak.torch_allocated_bytes`, `torch_reserved_bytes`, `nvml_device_used_bytes` | The current process's active PyTorch device allocations and reservation, and the total observed use of the NVIDIA devices by all applications. These gauges have different scopes. |

Resource probes run at major phase boundaries and roughly once a second during
work. The `Profile resource sampling` row records their duration and failures.
Short inner stages may have timing only. Brief allocations and short-lived
children can fall between samples. Missing counters are omitted. Only aggregate
rows are written, with up to 256 labels per table and excess labels grouped as
`other`. The file includes the command outcome after normal exit, a handled
failure or Ctrl+C. A forced process kill can prevent publication.

### Sapiens Pose batch utilisation

For a recognition run with SapiensID and the Sapiens Pose estimator enabled,
`--profile-json` includes the following diagnostics even when
`execution.rebuild.profile` is false. The file reuses the histogram in
`inference_profile.counts`. For a configured batch size of four, an example
with three source frames and five processed crops has these fields.

```json
{
  "sapiens_pose_batch_1": 1,
  "sapiens_pose_batch_2": 0,
  "sapiens_pose_batch_3": 0,
  "sapiens_pose_batch_4": 1,
  "sapiens_pose_batches": 2,
  "sapiens_pose_people": 5,
  "sapiens_pose_source_frames": 3
}
```

Every bucket from one through `pose.estimator.sapiens.batch_size` counts
successful Sapiens Pose model calls with exactly that many crops. Their
sum gives `sapiens_pose_batches`. Weighting each bucket by its size gives
`sapiens_pose_people`, including repeated views of one person. Cache hits,
failed CUDA attempts and SapiensID embedding calls do not contribute.
`sapiens_pose_oom_retries` counts recoverable memory failures separately.

Use `inference_profile.sapiens_pose` to interpret the histogram.

| Field | Meaning |
| --- | --- |
| `configured_batch_size`, `settings` | Configured crop limit and selected detector, mask, retry, cache and execution settings. |
| `mean_detected_boxes_per_frame` | Detector boxes passing the score threshold before pose deduplication. |
| `mean_requested_crops_per_frame` | Pose inputs reaching the raw estimator cache, including extra views and second passes. Reused final poses bypass these requests. |
| `mean_processed_crops_per_frame`, `mean_model_calls_per_frame` | Actual processed crops and successful model calls divided by original input frames. Empty frames and cache hits count as input frames. Neighbour lookups and retries add no frames to the denominator. |
| `mean_crops_per_model_call`, `batch_fill_ratio` | Mean successful batch size and the fraction of the configured capacity used. The example gives 2.5 and 0.625. A zero denominator gives JSON `null`. |
| `partial_batch_calls`, `by_pass` | Calls below the configured size, with a breakdown by pass. Check `min_effective_batch_limit` and `full_calls_at_reduced_limit` for batches filled up to a smaller CUDA limit. |
| `collection_windows` | Timings, counters, histogram and sampled resource peaks for successive sections of the Collect SapiensID evidence progress bar. |

Compare windows immediately before and after a slowdown. `collection` numbers
each collection in order without recording the scene ID. The interval starts
after `progress_before` and ends at `progress_after`. The profiler targets
20 cues and waits for a detector batch boundary. It never forces a partial
forward. The last window includes the final drain and checkpoint. A partial
run can have an incomplete tail with in-flight work. Runs that collect all
poses during the combined face scan have no separate collection windows.

Higher requested crops per frame suggest more people or retries. Compare
processed crops with raw cache hits and misses, then check the fill ratio,
`body_sqlite_checkpoint`, `rf_mask_extraction` and `pose_estimation` in
`stage_seconds`. Stage times overlap. Peaks reuse the regular sampler and
can be absent in short windows. The report retains the first 16 and last
16 windows across the command. `omitted_windows` counts any gap. Run totals
include every window.

## Run pipeline profiling

Set `execution.rebuild.profile: true` in the active v2 YAML and run recognition
normally. The existing `runs.summary.pipeline_profile` field now uses format 2.
It records scalar counters and timings only, with no scene URLs, SQL text,
embeddings, images or per-cue events. The number of fields does not grow with the
number of scenes. Profiling does not change model settings or force CUDA
synchronization.

- `stages` contains elapsed time on the coordinator thread.
- `worker_stages` contains summed elapsed time in explicitly instrumented media,
  pixel preparation, PMPose preparation and scan-writer tasks. These durations
  overlap both the coordinator and other workers; they are not CPU utilization.
- `counts` combines bounded counters from these participants, including HTTP
  requests/downloaded bytes, sprite cache lookups and actual sprite decodes.
- Every timer includes `calls`, `errors` and `seconds`. Normal iterator exhaustion
  is counted as a call but no longer as an error. Actual source failures still
  propagate and increment the error counter.

Useful stage families:

| Stages | What they include |
| --- | --- |
| `scene_input_prepare`, `media_read`, `media_http_headers`, `media_http_body` | Source verification and HTTP work, including scene-prefetch workers |
| `frame_materialize`, `sprite_decode`, `frame_input_wait`, `frame_queue_put` | Synchronous body-frame reads, sprite decoding, consumer waits and producer backpressure |
| `face_model_load`, `person_detector_model_acquire`, `pose_model_acquire`, `body_model_acquire`, `sam_model_load`, `model_release` | Lazy initialization/acquisition and phase cleanup; acquisition can include restoring parked CPU weights |
| `face_detection_batch`, `face_detection`, `face_embedding_batch`, `face_embedding` | Face inference API calls, including their cache/adapter overhead |
| `body_enrichment`, `person_detection`, `pose_estimation`, `body_embedding` | Sequential pose/backfill work and the detector/pose/identity stages |
| `pmpose_first_pass`, `pmpose_mask_refinement`, `pmpose_masked_second_pass` | Initial pose estimation and the mask-assisted refinement pipeline |
| `sam_image_embedding`, `sam_mask_prediction`, `mask_prompt_core`, `mask_validation` | SAM image features, per-person prompting, prompt selection and mask/box checks |
| `pmpose_prepare`, `pmpose_prepare_wait`, `pmpose_inference` | CPU crops, their consumption and inference/decoding, across both pose passes |
| `pixel_prepare`, `pixel_result_wait`, `face_crop_encode`, `body_prepare_and_encode`, `body_crop_encode`, `body_prepare_wait` | Pixel-worker work, encoding and waiting for prepared body inputs |
| `scan_sqlite_write`, `scan_writer_wait`, `body_sqlite_checkpoint`, `body_sqlite_write` | Complete-cue scan transactions and body-evidence persistence; the body-write timer alone excludes the caller's commit |
| `publication`, `auto_prune`, `retention_plan`, `retention_delete` | Publication and retention after recognition |

Timers are inclusive. For example, `pmpose_masked_second_pass` is inside
`pmpose_mask_refinement`, and `sam_image_embedding` is also inside refinement.
Do not add nested stages or worker/coordinator durations to estimate total time.
GPU-facing timers are host elapsed time, not CUDA kernel time; asynchronous work
can finish at a later transfer or existing synchronization boundary. Acquisition
timers may be nested in the first inference call.

The recognition outcome is first saved durably with `cutoff: before_auto_prune`.
After retention succeeds, fails or is interrupted, the same summary's pipeline
profile is refreshed with `cutoff: after_auto_prune_before_profile_write` and
`retention_outcome`. This final snapshot includes retention and model cleanup,
but excludes the final telemetry write and outer database/cache teardown. The
existing run status and `finished` timestamp retain their recognition-completion
meaning. An interrupted process or failed telemetry write can leave the earlier,
explicitly labelled snapshot; it does not invalidate the recognition outcome.

Export the latest finalized summary after the command exits, for example:

```powershell
sqlite3 -readonly faces_state.sqlite3 "SELECT summary FROM runs WHERE finished IS NOT NULL ORDER BY started DESC LIMIT 1;" > run-profile.json
```

Include the active YAML and code revision with the report. Compare fresh and
reused scene/cue counts before comparing timings. A cache lookup miss is not an
operational error, and a batch maximum does not describe actual batch occupancy.

### Contact and face calibration

Contact profile selection prioritizes partner-joint and wrong-side errors before
additional point recall. Compare complete reports, including clean-mask coverage;
a higher recall alone does not establish an improvement.

Run all four existing face recognizers on identical annotated detections:

```bash
python -m benchmarks.benchmark_face_recognizers faces.json --face-config facial_recognition.yml --false-match-rate 0.001 --output face-comparison.json
```

The JSON manifest is a list of records with `image` (relative to the manifest),
`face` (15 detector values: box, five landmarks, score), `identity`, `scene`,
`split` (`calibration` or `validation`) and `category` (`profile`, `occluded`,
`small`, or `ordinary`). Both identities and scenes must be disjoint across splits.
Only cross-scene pairs are evaluated. Each model receives its own threshold from
calibration impostors; validation never selects the threshold. The report includes
pair counts and false-match resolution, so an undersized holdout is visible.
`--max-pairs` bounds work per model and fails rather than silently truncating pairs.
Models load sequentially and retain their pinned-asset verification.

Evaluate the existing box ROI against the diagnostic profile ROI and calibrate
foreground sharpness with annotated NPZ arrays:

```bash
python -m benchmarks.benchmark_face_geometry faces.npz --output geometry-comparison.json
```

Required arrays: `box_roi`, `profile_roi`, `visible_truth` (N,H,W booleans),
`sharpness`, `sharpness_normalized`, `blurred` (N). This produces per-face ROI error
and blur-recall/sharp-face-rejection curves. It does not select production ROI or
blur thresholds automatically.

### Experimental contact policy switches

SAM is available for PMPose, ViTPose++ and Sapiens. Only PMPose verifies borrowed
temporal prompts through a second masked pose pass. Other backends retain measured
keypoint confidence and label prompt visibility as a confidence proxy.

The following options are opt-in until validated on held-out VTT cues:

- `pose.deduplication.contact_crop_variants`: expanded/sideways contact crops.
- `pose.refinement.negative_limb_prompts` and `joint_limb_ownership`.
- `pose.refinement.bidirectional_prompts`: next raw cue within the current batch;
  previous-cue recovery remains available at batch boundaries.
- `face.detector.candidate_score_threshold`: lower SCRFD candidates remain queries.
- `face.detector.alignment_retry_error`: one local landmark-repair attempt per face.
- `face.detector.landmarks_from_facebox`: opt-in crop-based landmark measurement
  for every face, preserving the original box and score. Compare point accuracy
  and added inference time on the same cues; failed/ambiguous crops mark landmarks
  unavailable and report their rejection reasons in the detection audit. No
  full-frame points are reused, and those faces cannot supply embeddings.
- `matching.body.identities.correct_contact_face_links`: independent clean endpoints
  may correct a body link and demote its body anchor, with reversible derived proof.
- `matching.body.identities.defer_contact_births` and `contact_birth_support`.
- `matching.body.identities.mixed_mask_score_penalty`: calibrate before changing zero.

Contact windows use cue indices, never assumed seconds between VTT thumbnails.
Raw face membership is preserved during contact body-link correction. Face-anchor
quarantine remains attachment-only; it is not a general automatic face demotion.

## Synthetic worker comparison

Linux, Python 3.12.16, nine logical CPUs available, OpenBLAS limited to one
thread. Each scene has three cues with one synthetic 128-dimensional face per
cue and six identities across the selection. Times are medians over three
repeats. RSS is the largest reported process peak in each group, including
earlier allocations in that process.

| Scenes | Workers | Full ms | Full peak MiB | Reuse ms | Reuse peak MiB |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 1 | 156.1 | 77.0 | 8.5 | 77.0 |
| 8 | 8 | 140.3 | 77.2 | 7.9 | 77.2 |
| 8 | 16 | 135.7 | 77.4 | 8.5 | 77.4 |
| 8 | 20 | 135.2 | 77.5 | 8.0 | 77.5 |
| 64 | 1 | 606.9 | 83.1 | 8.9 | 83.1 |
| 64 | 8 | 648.0 | 83.3 | 9.3 | 83.3 |
| 64 | 16 | 646.8 | 83.6 | 8.7 | 83.6 |
| 64 | 20 | 641.1 | 83.6 | 9.3 | 83.6 |

All 24 runs per selection returned the same decision digest. The smallest
full-rebuild median for 64 scenes used one worker. Keep the serial default
until the retained benchmark shows a repeatable gain on the target machine.
These small face-only fixtures do not predict large hybrid workloads.

To repeat from a development checkout set `OPENBLAS_NUM_THREADS=1` before
starting Python, then run the following in the repository root.

```python
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from benchmarks.benchmark_recognition_replay import fixture
from benchmarks.benchmark_recognition_retained import run
from stash_ai.recognition.database import FaceDatabase
from tests.test_recognition_clustering import setup

for size in (8, 64):
    with TemporaryDirectory() as directory:
        config = setup(Path(directory))
        with FaceDatabase(config.database) as state:
            fixture(state, size, 128, 6)
        result = run(config, all_scenes=True, namespace="ns",
                     workers=(1, 8, 16, 20), repeats=3)
        print(json.dumps(result))
```

### Run diagnostics in the portable profile

With `run --profile-json`, the optional `run_diagnostics` section contains
aggregate outcome counts, known rejection reasons (other values are grouped),
rebuild modes and SHA-256 fingerprints of effective settings and recognition
Python sources. With `execution.rebuild.profile` enabled, it also includes
the coordinator's rebuild profile, including CPU work, SQL execution and
lazy fetch timings. No SQL statements or per-observation records are exported.

Compare `pixel_wait/*` against `thread/pixel_work/*` and the three hybrid
subphases against their parent stage. Nested times and I/O deltas overlap.
For pixel tasks, `p50_upper_s` and `p95_upper_s` give approximate upper
bounds in seconds from a fixed histogram with 16 buckets per doubling,
rounded up to a microsecond. The profile keeps no per-frame timing history.
With CUDA sampling enabled, `mask_encode` covers the frame segmenter's
encode interval, including work enqueued around the forward pass.
For PMPose, compare sampled device times for `pmpose_forward` and
`pmpose_validation_reduce` with the host's `pmpose_validation_readback`.
The latter can include pending model work and is part of
`pmpose_output_validation`. The timing split adds no scalar transfers.

## Measuring body anchor influence

Choose the hashed IDs of accepted body anchors from `observations.jsonl` in a fragmentation export. Keep the report, config and matching database together locally.

```sh
python -m benchmarks.replay_body_exclusions report.zip --config facial_recognition.yml --database recognition.db --anchor "$FIRST" --anchor "$SECOND" --singles
```

The source opens read-only. Allow temporary space for two SQLite snapshots. The command rebuilds a no-omission control and each variant on fresh copies. It rejects stale anchor owners. Use `--by-shot` to expand each selection to the same owner, scan and shot. Omit anchor flags to replay the marked exclusions, or use `--only` for one exclusion.

Check `control.changed` first. The remaining deltas use that control as the baseline. Review switches independently. Dropping an excluded sample does not establish that its new owner is correct.

### Comparing scene reads and workers

Use the same retained snapshot for each combination. For example, run
`python -m benchmarks.benchmark_recognition_retained --config facial_recognition.yml --all-scenes --workers 1 2 4 --read-batches 64 256 --repeats 3`.
The default batch remains 64. Compare cold and cached trials separately.
The summary reports median elapsed time and sampled process peak RSS. The top-level
`identical_semantics` compares outputs across the entire matrix. Worker wall
intervals overlap each other and coordinator reads. Never add those totals to
estimate elapsed time. The coordinator's wall minus thread CPU includes both
scheduling and I/O.

Detailed body reports retain the first minimum's two indices during ordered
reduction, including veto-only witnesses. Only the numeric positions are cached.
The report resolves them against the current ordered bank before redaction.

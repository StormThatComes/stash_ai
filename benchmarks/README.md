# Offline benchmarks

For real-model mask and pose tuning on licensed, 500-pixel dance photographs, see the
[dance contact benchmark](data/dance_contact/README.md).

Run these scripts from the repository root after installing
`requirements-cpu.txt` plus `requirements-dev.txt`. In CI, all twelve scripts pass smoke tests
against small datasets. Fixtures use the current analysis format
and complete metadata. Benchmarks operate on synthetic data,
temporary local databases, or a Stash mock: they do **not**
connect to Stash or run GPU models.

```powershell
python -m benchmarks.benchmark_performance --frames 400 --labels 28 --repeats 3
python -m benchmarks.benchmark_merge_pipeline --frames 400 --labels 28 --repeats 3
python -m benchmarks.benchmark_marker_matching --markers 1000 --labels 1 --repeats 5
python -m benchmarks.benchmark_retained_merge --frames 400 --labels 12 --weak-labels 108 --repeats 5
python -m benchmarks.benchmark_occurrences --frames 500 --labels 100 --repeats 5
python -m benchmarks.benchmark_cleanup_sql --markers 2500000 --legacy-time-budget 5
python -m benchmarks.benchmark_rethreshold --scenes 6 --frames 600 --labels 12 --repeats 5
python -m benchmarks.benchmark_tag_cascade --markers 100000 --batch-size 200 --repeats 3
python -m benchmarks.benchmark_scoped_reports --scenes 9000 --selected 32 --repeats 3
python -m benchmarks.benchmark_run_history --frames 128 --labels 12 --repeats 3
python -m benchmarks.benchmark_pinned_proofs --frames 256 --labels 12 --repeats 3
python -m benchmarks.benchmark_state_compression --frames 729 --labels 128 --repeats 5
```

| Script | What it measures |
|---|---|
| `benchmark_performance` | Marker construction and merging, including output hashes |
| `benchmark_merge_pipeline` | SQLite-backed merge, its stages and a mocked API |
| `benchmark_marker_matching` | Re-merge against existing markers; full synchronization and matching time, logical snapshot and Stash hashes |
| `benchmark_retained_merge` | Shared observations, single-model temporal markers and CPU merge with broad prediction retention, hashing every stage |
| `benchmark_occurrences` | Selection of representative Occurrence points |
| `benchmark_cleanup_sql` | SQL-based candidate discovery, excluding API and deletion cost |
| `benchmark_rethreshold` | Threshold updates, Check/Apply time and decoding, evidence writes, result and `result_index` hashes, excluding merge/API |
| `benchmark_tag_cascade` | Popular-tag cascading versus prior batched relationship detachment; total time, longest transaction, mutation counts and retained-state hashes |
| `benchmark_scoped_reports` | Cache report and complete Check/Apply for a small selection in a larger database, writer versus preview: duration, SQL statements, writes, decoding, output hashes |
| `benchmark_run_history` | History enabled/disabled during fresh inference, cache reuse and checkpoint resume: duration, RSS, SQL, retention and raw-result equivalence |
| `benchmark_pinned_proofs` | Full result writes with published/pending/recovery evidence, writer and preview: duration, RSS, decoding and final-state equivalence |
| `benchmark_state_compression` | zlib level 6 vs 1 using identical scene/marker evidence: compression time, BLOB size and decoding equivalence, excluding JSON encoding, SQLite and GPU |

`results/scoped_reports_2026-10-07.json` compares PR 4 to PR 5 for
32 selected scenes and four models with either 900 or 9,000 scenes
in the database. With 9,000 scenes, median preview report time
fell from 437 to 7 ms, Check/Apply writer time from 201 to 12 ms,
and Check/Apply preview time from 420 to 15 ms. Output hashes
remained identical, raw evidence was unchanged, and no variant
decoded prediction BLOBs. Post-fix SQL statement count stayed
constant at both database sizes. These are local synthetic
workflow measurements without models or API.

Every script also supports direct execution by path, e.g.
`python benchmarks/benchmark_performance.py`. Benchmarks comparing
application versions without `--project` target the application
directory independently of the terminal's current directory.

For comparison against an earlier source-tree copy:

```powershell
python -m benchmarks.benchmark_performance --project C:\previous_build\stash_ai
python -m benchmarks.benchmark_merge_pipeline --project C:\previous_build\stash_ai
python -m benchmarks.benchmark_rethreshold --project C:\previous_build\stash_ai
```

The selected directory must contain a complete installation:
`stash_ai.py`, `update_stash_ai.py`, and the `stash_ai/` package.
Compared revisions must expose the current APIs required by the
scripts: `union_intervals(..., borrow=True)`, NumPy-array filtering
through `select_scores`, `MergeDiagnostics`, and
`StateStore.result_metadata`. Benchmarks do not adapt their calls
to older interfaces.

Benchmark tools and the Stash mock come from the current
repository, so the target installation's tests do not need
to be run. Use identical data and parameters; output hashes
may also differ when application behavior changes.

`benchmark_tag_cascade` creates only its own temporary SQLite
database and does not accept `--project`. It models indexed
relationships between tags, markers, scenes and images while
omitting network operations, hooks and Stash object loading,
giving pre-detachment an optimistic cost. Fixture cloning and
hash verification are excluded from the timed portion.
The database uses WAL/NORMAL and immediate write transactions,
matching Stash v0.31.1. See
[cleanup performance](../docs/archive/cleanup-performance.md) for the
results and the selected cleanup strategy.

`benchmark_merge_pipeline` reports the JSON and compressed
BLOB sizes of each snapshot. When comparing storage formats,
use `input_sha256`, `logical_snapshot_sha256`, `stash_sha256`
and operation counts. `snapshot_sha256` covers raw BLOB bytes,
which can change even if logical results remain identical.
Decoding and hashing for verification occur outside the
measured interval.

`benchmark_marker_matching` first publishes disjoint intervals,
then measures re-synchronization of those same markers.
`--labels` distributes them across multiple primary tags,
`--point-only` tests point-marker publication, and `--cleanup`
also includes checking marker existence before cleanup.
The script supports `--project` and `--output`. When comparing
revisions, use the same script and settings; hashes and counts
must match. Verification is excluded from timing; results include
local snapshot writes without inference or API latency.

`benchmark_rethreshold` measures results written by the selected
application version with populated validation metadata by default.
Use `--mode scene` or `--mode markers` to change only scene
or marker thresholds; `--mode combined` (default) changes both.
Use `--legacy-metadata` to measure initial metadata population
for older cached results. This option deletes only derived
metadata inside the temporary benchmark database. The report
separately reports evidence decoding and planning time for
`Check` and `Apply`, while total time includes transactions and
threshold writes. Hashes cover input BLOBs, effective results
and completion indexes.

Scripts print JSON to stdout. `benchmark_merge_pipeline` and
`benchmark_occurrences` also support `--output PATH`. Use a new
filename for each measurement:

```powershell
python -m benchmarks.benchmark_occurrences --output benchmarks/results/local_occurrences.json
```

Local `local_*` result files are gitignored. Historical measurements
in [results](results/README.md) are reference data: do not overwrite
them during routine runs. Synthetic benchmark timings are not
forecasts for processing an entire library.

`benchmark_retained_merge` retains 12 strong/supporting and 108 weak
observations per frame at a publication threshold of 0.8 and
retention floor of 0.1. Use `--weak-labels 0` to test a case
without extra weak observations. For version comparisons, run
the same script and settings with a different `--project` path.
Identical hashes for the input and three stages verify evidence,
marker and data consistency. The complete `merge_cpu` measurement
includes building and merging markers before SQLite writes or
Stash API calls.

### Cold scan equivalence and rebuild scaling

Compare fresh recognition databases from the same configuration, Stash scope and
VTT sources. Supply each scene from the timing run. The comparison opens both
databases read-only, chooses the latest completed scan of each scene, and checks
its ID, face rejections, candidate decisions, linked faces and body decisions.
It prints one JSON record per scene and exits with status 1 when observations differ.
Compare the `Recognition VTT` and `pixel_result_wait` stages in the two run profiles
alongside these decisions.

```bash
python -m benchmarks.compare_recognition_scans before.sqlite after.sqlite --scene-id 30 --scene-id 31
python -m benchmarks.benchmark_recognition_replay --scene-counts 28 56 112 --repeats 3
```

The second command reports time, partition equivalence and comparison counters
for each independent synthetic rebuild, scene count, storage mode and repeat.
Its fixture contains three face observations per scene and six identities.

To use recorded face and body evidence with the configured rebuild settings, run
`python -m benchmarks.benchmark_recorded_rebuild --config facial_recognition.yml --scene-counts 7 14 28`.
It takes a read-only SQLite snapshot and makes a separate working copy per trial.
Allow space for both copies and rebuild scratch. Each size uses the same ordered
prefix of scenes, with the most recent complete scan per scene. Results include
the effective selection after expansion, comparison counters and reuse modes.


## Run history overhead

`python -m benchmarks.benchmark_run_history --frames 128 --labels 12 --repeats 3`
compares run history on/off for fresh inference, cache reuse
and checkpoint resume. Every sample runs in a separate process.
The report records wall/CPU time, changed SQL rows in state and
history databases, process peak RSS, database sizes, and
separate retention cost. Completed raw-result hashes must
be identical; the cache variant must not perform prediction.
Retention removes 40 completed fixture runs while protecting
proofs. The fixture exercises actual orchestration, VTT/PNG
and checkpoints using a synthetic CPU tagger. It does not
measure a production ML backend or network access, and peak
RSS also includes fixture preparation.

`captured_at` is fixed only in the fixture so comparisons
of BLOBs are not affected by sample execution time.

The CI measurement [run_history_2026-10-07.json](results/run_history_2026-10-07.json)
shows median off/on times of 139/167 ms for fresh inference,
5/33 ms for cache reuse, and 53/84 ms for resume.
Overhead includes opening/closing history, fingerprinting
code, and reading package metadata. History-write counts
are 7, 5 and 7, respectively. This is a small synthetic run,
so compare absolute time as well as the overhead percentage.

## Result-writing overhead with pinned evidence

`python -m benchmarks.benchmark_pinned_proofs --frames 256 --labels 12 --repeats 3`
measures the full scene+marker result write for four sources
while published, pending, and recovery proofs coexist, including
sparse dry-run. Every sample uses a new process and database.
The baseline disables only reuse of lazily loaded pinned
proofs within the call; the remaining code is identical.
Evidence preparation and hash verification are not timed.
The report includes wall/CPU time, process peak RSS
(including fixtures), snapshot decoding count and SQL writes.
All persistent results, archives, snapshots, recovery and
indexes must have identical hashes; dry-run additionally
preserves the source database byte for byte.

The CI measurement [pinned_proofs_2026-10-07.json](results/pinned_proofs_2026-10-07.json)
shows writer 412 → 283 ms and preview 405 → 279 ms
(medians of three repetitions). Snapshot decoding dropped
from 48 to 24, while SQL-write counts remained 40 for the
writer and 48 for preview. Entire-state verification hashes
match, and all eight pinned records remain archived.
The approximately 31% improvement applies to this synthetic
write with large proofs, excluding inference and API overhead.

`python -m benchmarks.benchmark_input_transport --reads 200 --urls 10000`
compares three separate deadline stages with one owned read worker using the same
mock HTTP/JSON payload. It also compares a URL/hash dictionary with zero-cache
media verification backed by temporary SQLite. The checked-in October 10 result
shows 600 -> 200 worker starts (986 -> 2,690 mocked reads/s), and Python peak
memory 1.97 MB -> 23 KB for 10,000 unique URLs. SQLite used 1.19 MB of temporary
database pages with a 64 KiB page cache and took 0.25 s versus 0.04 s for the
in-memory dictionary. These are controlled overhead measurements, not network
or end-to-end inference speedups. Media bytes stay in RAM; only hashed URL keys
and checksums spill. RunInputs also spills its manifest identity ledger, and
closes both ledgers after producers have joined.

`python -m benchmarks.benchmark_model_pipeline --iterations 20` checks identical
WD RGB preprocessing, sparse/dense probability selection, and max aggregation
against the earlier algorithms. It includes a tiny CPU JoyTag-shaped network to
measure optional profiling overhead; these model-independent timings are not
GPU or end-to-end inference claims. Probability floors are rounded upward to the
first representable float32, cached across rows, with widened comparisons kept
for other dtypes/ranges. Max aggregation keeps one running row; top-k is unchanged.

`python -m benchmarks.benchmark_evidence_processing` measures controlled costs
for 5,000 checkpoint frames in 100 chunks, one proof selected from 200 archives,
and 500 contributions sharing frozen options. The October 10 result records
checkpoint restore 93 -> 60 ms (Python peak 2.57 -> 2.44 MB), archive replay
44 -> 0.77 ms with 201 -> 2 decodes, and policy validation 500 -> 1 calls.
Every chunk and its boundary still validate; selective archive reads verify the
stored key against the decoded proof signature. Policy/settings keys include
value types and live only within one bounded operation scope, while exclusions,
thresholds and each contribution continue to validate independently.


`python -m benchmarks.benchmark_runtime_metrics --iterations 10000 --scenes 64 --repeats 3`
compares the earlier metric-ingestion and history-throttle paths with lazy
allocation, serializes eight scene envelopes versus one aggregated chunk, echoes
those pre-serialized payloads through a spawned process pipe, and times a full
64-scene merge including durable snapshots and writes to a zero-latency mock
Stash. The full merge compares one-scene worker tasks with bounded chunks and
alternates trial order. It checks identical scene state, snapshots and counters;
process startup is included in merge time but excluded from pipe timing.

The October 10 result records 10,000 -> 1 initial histogram allocations and
10,000 -> 0 counter snapshots for throttled history checks. Eight profiled scene
envelopes serialize to 4,096 -> 1,064 bytes. Serialization, pipe and complete
merge timings are included in the JSON result; pipe overhead and process startup
can dominate these tiny payloads, so smaller transport is not a guaranteed
end-to-end speedup. This is a controlled synthetic merge, not the deferred
retention stress benchmark. Model-report counters aggregate per chunk; merge
diagnostics stay per scene to preserve publication-failure accounting.

## Parallel recognition rebuild

`python -m benchmarks.benchmark_recognition_parallel --scenes 480 --people 96 --dimensions 512 --workers 1 8 16 20 --repeats 3`
compares cold and valid-cache rebuilds on disposable synthetic retained evidence.
All working replay data stays in RAM; temporary durable input databases belong
only to the benchmark. No models, private library, FFmpeg or Stash service are
used. The report checks semantic hashes across modes/worker counts and records
effective CPU/native limits, per-stage wall time, process CPU, queue estimates
and RSS after each trial (not peak RSS). Use `--dimensions 128` for SFace-sized
vectors, and `--queue-bytes` to compare admission overhead.

This orthogonal-identity fixture is a correctness/scaling probe, not a realistic
merge or face-accuracy benchmark. It does not choose a new application default.
Representative 24-core measurements remain necessary for that decision.

Hybrid SapiensID nomination: `python -m benchmarks.benchmark_hybrid_lookup
--identities 256 --samples 8`. It checks candidate-set parity between exhaustive
witness means and blocked centroid means at 4096 dimensions, with one BLAS
thread. See `results/hybrid_lookup_2026-10-25.json`; this excludes exact merge
gates, model inference, media and SQLite and is not an accuracy benchmark.

### Recognition scale III: manual performance runs

`benchmark_recognition_retained` now preserves face quality, independent body
observations, shared person evidence and body membership. It excludes all crops,
uses private disk databases, and checks both face and body decisions. The source
is read-only. Start with a small explicit scene selection and `--workers 1 2`;
100/1,000/10,000-scene runs require deliberate local invocation with sufficient
SSD space. No large benchmark is added to CI, including main-branch CI.

CI exercises only tiny semantic/resource fixtures. It asserts outcomes, bounded
storage and transaction behavior, never wall-clock speed. No new GPU/model
smoke or downloaded asset is required. Production timings need a separate run on
the intended hardware; synthetic tests do not predict GPU throughput.

Run `python -m benchmarks.benchmark_rear_index --profile library --scenes 10000 --face-config facial_recognition.yml`
to compare selective rear-gallery nomination against exhaustive changes on synthetic
two-person VTT scenes. The workload has 300 cues per scene, 210 with two body
observations, recurring performers, clothing changes and visually similar partners.
It reuses 576 dense 4096-dimensional view vectors. The output reports true changes,
nominated scenes, missed changes, SQLite footprint, SQL statement count and process
I/O where available. Supplying the recognition configuration uses its work directory.
Without a configuration, the benchmark runs in memory.

### Sapiens Pose on the same VTT scenes

Run from the repository root with the usual Stash connection and model paths. The benchmark reads scenes from Stash, scans and rebuilds in a new temporary database per variant, and writes the comparison JSON to stdout. Allow room for the temporary scan, cache and rebuild files. Use the same three to five scenes, including one with overlapping people.

```sh
python -m benchmarks.benchmark_sapiens_pose --config facial_recognition.yml --scene-id 30 --scene-id 51 --scene-id 55 --cuda-variants > sapiens-comparison.json
```

The baseline uses Sapiens 0.6B, four people per batch, FP32, CPU decoding, Spline36 face alignment and eight scan workers. Each subsequent run changes one setting (0.3B, batch six, Lanczos4, or twelve scan workers). `--cuda-variants` also compares FP16, BF16 on supported devices, and CUDA decoding. All variants run with pipeline profiling and sampled CUDA events. A fresh database and inference cache measure first-scan performance. Weight installation and OS file caching can affect the first measurement. Preinstall both variants before timing.

Compare `vtt_seconds`, the batch histogram, and the per-stage times. CUDA events give device time and the host forward timer includes dispatch overhead. Readback time can include waiting for prior GPU work. Compare output points on matching boxes, face associations and withheld contacts. Pass `--labels labels.json` in the crowded VTT format to score false joins, missing poses and fragmentation across labelled appearances. Entirely unlabelled runs can only show changes in assignments.

Production profiling uses `recognition run --profile-json FILE`. Set `execution.rebuild.profile: true` and `execution.gpu.profile_every_n_batches: 10` for sampled device times and raw-pose cache counters in `inference_profile`. `execution.gpu.sapiens_precision` accepts `fp32`, `fp16` and `bf16`. Enable `execution.gpu.sapiens_device_decode` to return compact points. The existing inference-cache and CPU residency budgets govern raw keypoint reuse and parking verified weights between sequential scene windows.

### Sapiens output projection

If the CUDA profile points to Sapiens forward time, compare the pinned FP32 export
with a compact terminal convolution on representative RGB person crops. Supply
multiple crops to measure the intended batch size. The command verifies heatmaps,
joint visibility, coordinates and scores after reloading the export. It reports
median synchronized forward times. An optional output path retains the verified
experimental archive. Set `execution.gpu.sapiens_coco17_head: true` to apply the
same projection in recognition after verifying the original pinned weights. The
default uses the full head. Switching the projection isolates its cached results.

```bash
python -m benchmarks.benchmark_sapiens_head --config facial_recognition.yml --crop person1.png --crop person2.png --export coco17.pt
```

### Replaying edited Builder plans

Run `python -m benchmarks.compare_fragmentation before.zip after.zip --fixed-controls`.
In addition to the original split tests, `frozen_builder` reports physical sample
exclusions, scene exclusions and positive labels from the first archive. Only
uniquely matched independent samples vote for an owner's baseline group.
A missing assignment, a changed measurement or an owner with conflicting
labels cannot prove a correction. Scene exclusions also inspect new claims.
Keep the ZIPs and the resulting locations local.

### Review body anchors excluded in Builder

Run `python -m benchmarks.replay_body_exclusions REPORT.zip --config POLICY.yml --database DB`.
This requires the matching retained scans. It takes a read-only backup and repeats body
planning and arbitration in a temporary copy with excluded bodies barred from voting.
Face memberships remain frozen. Differences from stored memberships can include policy
changes. Output uses report aliases. Nothing is published.

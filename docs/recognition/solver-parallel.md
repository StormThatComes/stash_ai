# Parallel merge solver

The shipped policy loads `facial_recognition_execution.yml` from its directory.
For `report-merge --solve`, the loader then applies the sparse sibling
`facial_recognition_solver.yml` over those execution settings. Keep the three
files together. A full solver export or an existing standalone v1/v2 policy
continues to load on its own. The requested parallel trial count remains a CLI
setting (`--solver-trials 8`).


[Documentation index](../README.md) · [Recognition workflow](../facial-recognition.md)

- [Usage](#usage)
- [Resource profiles](#resource-profiles)
- [Console progress](#console-progress)

The solver keeps recognition thresholds and retained-input contracts unchanged.
Execution options have a joint CPU ceiling (1–16), a trial count and an optional
memory admission ceiling. Each trial has one shared working budget for its
history database, inner replay database, reservations and evictable cache.
Additional reference/plan/queue headroom covers allocations outside that accounting.
The configured rebuild limit is a maximum: the solver divides its total memory
budget across requested trials and enforces a smaller working limit when needed.
This conservative admission estimate is not a hard operating-system RSS limit. If CPU or memory admission
cannot accommodate the requested trial count, the command fails before baseline
or candidate trials instead of silently reducing concurrency. The error reports
the requested/admissible counts and every insufficient resource, including CPU
budget/availability or RAM budget, per-trial estimate and required total.

Run `python -m benchmarks.benchmark_solver_parallel --max-trials 16` for repeated
1/2/4/8/16-CPU comparisons. These synthetic fixtures measure search behavior, not
real-library accuracy or guaranteed speedup. Solver profiling is opt-in and
includes rebuild phases, SQL, numerical worker utilization and process CPU time.

Implementation stack: resources/profiling; isolated evaluation; parallel search;
shared inputs/cache; face/hybrid kernels; complete body proofs and rivals.

## Usage

```powershell
python stash_ai.py recognition report-merge --performer-set 900,901 --solve --face-config facial_recognition_solver.yml --solver-cpus 16 --solver-trials 8 --solver-memory-mb 65536 --profile-solver --checkpoint solver.json
```

Use `--profile-json solver-profile.json` for a separate, bounded file with
phase timings, measured RAM, GPU memory and disk usage across the coordinator
and parallel trials. [Profile fields and sampling](benchmarking.md#shareable-cli-profiles).

Default execution remains one trial using the existing rebuild settings. Explicit
solver execution limits BLAS to one native thread and allocates inner workers
from the joint CPU ceiling. Baseline may use the whole CPU allocation. Trial
workers use threads for local cohorts to avoid nested process pools.

`--solver-cpus 16` alone still runs one trial. Add `--solver-trials 8` to
request up to eight simultaneous candidate trials. Preparation and baseline
must finish before these trials can start; neither phase is a parallel search.

`--solver-scheduling batch` generates bounded batches and applies results in
submission order. `async` refills on completed results; its trajectory depends on
completion timing. The journal records dispatch/retirement order so either mode
can resume its original trajectory. Pending configurations are deduplicated.
Completed worker results are checksummed before application; interruption retains
finished results, cancels queued work and signals running workers cooperatively.
Unexpected worker exceptions propagate. Resource-limited trials are reported as
failed and never become winners. Only the coordinator writes the winning YAML.

Spawned trials return small assignment changes directly. Larger changes travel
in a checksummed file under the invocation's configured work directory. A trial
checkpoint preserves a recoverable sidecar until the completed result has
been applied. The coordinator verifies the checksum before using the delta.
Dispatch transitions share one durable append. Journals created by earlier
versions retain their individual event records.

## Resource profiles

Both commands read models, detection, matching and portrait settings from the
same policy. The solver overrides execution settings for eight simultaneous
trials sharing 16 CPUs and a 64 GiB admission budget.

| Setting | `facial_recognition_execution.yml` (run) | `facial_recognition_solver.yml` (solver) |
| --- | --- | --- |
| Rebuild working maximum | 40 GiB | 5 GiB per trial |
| Evidence / matrix cache | 8 / 64 GiB configured; matrices share the 8 GiB cache | 1 GiB / 512 MiB per trial |
| CPU work queue | 1 GiB | 128 MiB per trial |
| Face / body reference limits | 4 / 4 GiB | 1 / 1 GiB per trial |
| Global body witness embedding cache (within body references) | 16 MiB | 64 MiB per trial |
| Body matching plan limit | 2 GiB | 256 MiB per trial |
| Rebuild workers / cohort backend | 16 / threads | CLI allocation (1 without flags) / threads |
| Hybrid nomination device | measured CPU or CUDA (`auto`) | CPU |
| Disk-mode storage | SSD | Shared snapshot and private mutable trial databases on SSD |

The solver YAML does **not** set the number of trials or the total CPU/RAM
budget. Pass all three flags from the example above. At 16 CPUs and eight trials,
the planner reserves eight coordinator slots and shares the eight remaining
CPU slots across active trials. With eight active trials, each numerical window
has a one-worker allocation and runs on its coordinator. With one active trial,
a window can borrow up to eight helpers. Windows release their slots after ordered retirement.
Asynchronous scene prefetch reserves one helper until its read completes. Initial evidence measurements,
the optional strict input comparison and baseline can use up to 15 inner workers while the candidate
pool is idle. Each uses the admitted per-trial memory limit.

The conservative maximum admission is **7.375 GiB per trial**: 5 GiB working,
1 GiB face references, 1 GiB body references, 0.25 GiB plans and 0.125 GiB queue
headroom. Eight trials therefore admit at most **59 GiB**, leaving 5 GiB of the
explicit 64 GiB budget unassigned. The 1 GiB evidence cache is already inside
the working budget, and the 512 MiB matrix cache is inside the evidence cache.
Admission may reserve less for references when the retained input is small.
These are not OS RSS caps or a guarantee that every 10,000-scene replay fits.
If a trial exceeds its working limit, reduce the trial count and raise its
configured working maximum only within the total machine budget.

On a 96 GiB host with heavy scratch I/O, try a 72 GiB admission budget and four
simultaneous trials. In the existing `execution.rebuild` mapping of
`facial_recognition_solver.yml`, set `storage: memory`, `memory_mb: 12288`,
`cache_mb: 2048` and `matrix_cache_mb: 1024`. Append the following flags to the
usual solve command.

```text
--solver-cpus 16 --solver-trials 4 --solver-memory-mb 73728 --profile-solver
```

With the shipped reference, plan and queue limits, the four trials admit at most
57.5 GiB combined. Private mutable replay databases use RAM and the immutable seed
is shared on disk. Compare baseline duration and completed trials per hour on the same
inputs before increasing concurrency. `execution.rebuild.body.witness_cache_mb`
controls the decoded embedding cache for global body comparisons. The effective cache
fits within the body reference and available working budgets.

To split an existing v2 policy, move its complete `execution` mapping into
`facial_recognition_execution.yml` alongside `version: 2`. Replace the mapping
in the policy with `execution_file: facial_recognition_execution.yml` and place the
shipped execution-only solver profile beside it. Relative model and database paths
resolve from the policy directory. Explicitly selecting an older complete solver
configuration continues to use that file's own policy and resources.

The 96 GiB `replay_snapshot_mb` setting is a per-image disk ceiling. Source
snapshots, parallel private replay images, caches and the recognition database
can coexist, so it does not enforce a combined 300 GB SSD budget. Measure disk
usage on retained subsets before running all 10,000 scenes concurrently.
Rebuild checkpoints are disabled for solver trials; use `--checkpoint` for
solver search recovery. `--profile-solver` controls trial profiling.

## Console progress

Before copying the report snapshot, the console prints `execution: request`
with the requested CPU/trial limits and a reminder that baseline runs alone.
After resource planning, `execution: plan` prints the admitted limits, before
checkpoint validation, diagnostic measurements and replay preparation. Previously
this plan was hidden until all those stages completed.

An admitted plan preserves `requested_trials`. Insufficient resources produce
an error with a nonzero exit code, including with `--progress-style off`.
No baseline, candidate trial, checkpoint or result export is started by an
admission failure. Automatic memory admission uses 80% of available RAM.
The per-trial amount is conservative admission accounting, not measured RSS.
`rebuild_memory_gib` shows the effective per-trial working limit and
`configured_rebuild_memory_gib` shows the original YAML maximum. For example,
a 30 GiB configured maximum and a 64 GiB total solver budget with four trials
give each trial at most 16 GiB including additional headroom; the solver no
longer demands two full 30 GiB allocations per trial. Disk-mode trials keep private
mutable state in scratch SQLite files with capped page caches. In RAM mode the
databases share the trial's working limit. Source snapshots remain on disk under
`execution.rebuild.replay_snapshot_mb`.

The baseline uses the same effective memory limit as candidate trials, including
spawned workers and reused worker caches. Runtime limits are included in checkpoint
signatures and never replace the user's YAML values or the winning configuration.
The 1 MiB schema floor plus headroom must fit every requested trial; otherwise
admission fails before evaluation. Admitting a budget does not guarantee the input
fits it: a larger replay fails with a typed resource error naming the owner, actual
shared limit and reservation totals. Reducing trial count increases available
memory per trial. Automatic serial execution retains its existing behavior when
the configured ceiling exceeds detected available RAM. An explicit
`--solver-memory-mb` replaces automatic admission and must be chosen to fit
the machine; it does not allocate or enforce an operating-system RAM limit.

Auto and compact display the trial budget, fresh and restored attempts, failures, best result
and one live row per pending trial. Baseline runs alone. Candidate rows distinguish startup,
evaluation and completed results waiting for application. Batch scheduling shows the earlier
trial holding up application. Free slots can mean the search needs a pending result before it
can propose another configuration. The median uses recent successful fresh replays. Recovered errors and repeated failures of the same stage and budget appear as separate totals.

A persistent event records the baseline, first feasible solution, a change in the best result
or a trial error. Redirected output uses one periodic summary per minute. The verbose style
also prints parameter changes, group details, worker timestamps and PID. Use `--progress-style off`
to disable progress. Numeric durations on work rows describe observed work. An old completion
time during a live heartbeat can indicate blocking native or SQLite work.

Worker rows include current process RSS, measured CPU in cores and the planned per-trial
memory budget. The coordinator has its own process row and uses the admitted CPU count as its denominator. Sampled worker RSS includes idle pool PIDs, reports the oldest sample age and excludes stale CPU readings. Inner numerical process samples are collected when blocks return. Saturated telemetry queues count dropped updates and retry without blocking replay. RSS includes shared pages and planned
memory is an admission figure. Scratch leases report reserved bytes on the scratch volume.
Replay uses retained observations and does not initialize GPU models to collect telemetry.

Preparation, prediction collection and solver feedback are named stages too.
Worker snapshots use a bounded, nonblocking channel and are retried once a second;
slow output cannot create an unbounded telemetry backlog. Only the coordinator
writes console messages to stderr, so JSON stdout stays clean. Scheduling,
checkpoint order and winner selection do not consume telemetry; batch order
stays unchanged and async search still depends on completion timing.
`--progress-style off` disables the telemetry channel and worker reporting
threads. `--profile-solver` is not required for live progress.

Each trial preserves full production replay, chronological identity updates,
competitors, exclusions and original-core guards. Parallel ablations are separate
experiments, never automatically combined. More trials per second do not imply a
better result per second: compare both quality-at-time and time-to-quality.

Spawned trials share content-addressed packed numerical banks and matrix products
through read-only memory mappings in a disposable directory beside the seed.
A SQLite reservation ledger bounds published arrays; contention falls back to
exact local computation. Private replay databases still contain their own retained
rows. Shared files contain no executable pickle and never cache merge decisions.
The directory outlives workers and is removed after their shutdown, including on
interruption. With sufficient inner CPU budget the next scene is prefetched on an
isolated read-only connection; its CPU slot is deducted from numerical workers.

Face diagnostics use the same CPU allocation as the rebuild. Complete reference
banks are measured concurrently, preserving float64 tile order, weakest-witness
tie breaking and coordinator-owned caches. Hybrid nomination multiplies bounded
centroid tiles concurrently; every incident rival remains eligible. A batch
retires completely before exposing its results, so consumers can safely request
exact proofs from the same pool. Oversized work uses the original serial path.

Global body consolidation now batches exact proofs across candidate pairs,
original cores and inherited face vetoes. Witness loading and comparison-budget
charges remain on the SQLite owner. Workers retain the original float32 dot and
accumulation order. Both all-competitor centroid passes use bounded parallel
matrix tiles; every rival within the rounding envelope still receives an exact
proof. Near thresholds, weak rivals and missing original witnesses keep their
existing acceptance rules. No top-k truncation or approximate merge acceptance
is introduced.

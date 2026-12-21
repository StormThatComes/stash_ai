# Reviewing identity continuity

The identity v5 objective breaks ties after evidence preservation and
existing set-quality checks. For each group it counts independent scoring
units assigned to the same identity in different scenes. Unassigned units
remain in the denominator. The worst group precedes the mean across groups
with at least two scenes. Split, cast, exclusion and outside guards retain
priority. Inspect divided cues separately from unassigned samples.

In Solver Builder select portraits and open VTT groups. Double-click a result
or use Evidence to see the run history, current checks and simulated subset.
Double-click a witness to inspect its scene and cue. Only Add to draft edits
the plan. Missing retained evidence is shown explicitly.

Run `python -m benchmarks.view_incremental config.yml --repeats 5` on a
readable database. Use `--scenes 1 2 3` for selected scenes. A serial baseline
and its repetitions share a bounded numeric comparison cache in memory.
Review the assignment and plan fingerprints, blocker totals, candidates, cache
hits, warm p95 and peak traced Python allocations. These exclude model
inference and GPU memory. A zero-hit comparison is inconclusive. The normal
derived cache stores only numeric facts under ordered, versioned witness and
provenance keys. Every plan reassesses competition and physical presence.

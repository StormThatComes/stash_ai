# Solver Builder export modes

Use **Export mode** above the scene list. The report uses a snapshot of the open goals, including unsaved edits. With an empty plan, **Export latest run…** uses the last retained rebuild. No export contacts Stash, runs inference or writes to the recognition database.

| Mode | Use it for | Contents |
| --- | --- | --- |
| Standard | Initial review | Existing compact report with selected hard controls and optional VTT diagrams. Default. |
| Extended | Diagnosing fragmentation and contact errors | Standard plus all labelled pairs, numeric similarities, geometry, observed decisions, profiles and redacted configuration. No raw embeddings. |
| Replay | Local experiments on identity assignment | Extended plus private reusable face and body vectors and selected measurements. The GUI asks for confirmation. |

**Keep Replay private.** It contains biometric vectors. All modes omit source frames, photos, crops and thumbnails. Even Standard and Extended can reveal identities through stable keys, scene and performer numbers, silhouettes, motion, landmarks or similarities. Clearing **VTT diagrams** removes the HTML viewer. Numeric geometry remains in the diagnostic modes.

## Gathering evidence

An existing scan can supply its retained measurements. For the history of rejected candidates and intermediate decisions, add `--review-trace` to an ordinary recognition run on a small selection of fresh scenes. The normal publication settings still apply to that run. Reused scans or cached stages cannot reveal intermediate operations that never ran during recording. A later export cannot reconstruct missing history.

Use `--review-body-variants` when you also need a controlled comparison of three body inputs. It enables tracing and runs extra SapiensID forwards on admitted subjects. Both flags are off by default. The additional variant scores never serve as matching or admission evidence. For an existing foreground probe, [the owner audit](owner-audit.md) explains the separate production evidence.

For a labelled export, save a draft and use the same policy, database and scope as in Builder. Use `--latest-run` in place of `--draft plan.json` for an unlabelled export.

```powershell
python stash_ai.py recognition report-fragmentation --draft plan.json --export-mode extended --compare-with previous.zip --output extended.zip
python stash_ai.py recognition report-fragmentation --draft plan.json --export-mode replay --output private-replay.zip
```

The GUI's **Compare last** uses the most recent successful export from the same window for Extended and Replay. **Choose ZIP…** pins an explicit baseline, including in Standard. **Clear** disables comparison. The first export needs no baseline. The destination must be new. A failed comparison cancels publication and preserves the previous file.

## Diagnostic index

Read `summary.json` for coverage, missing inputs, omissions and mode. Use the existing [archive guide](reports.md#reading-the-archive) for the common files. The following entries cover the 24 diagnostic questions. Some need a traced collection or a private replay experiment.

| # | Question | Where to look |
| --- | --- | --- |
| 1 | Which measured faces match? | `similarity/face.f32` and row addresses in `similarity/index.json` |
| 2 | How similar are the SapiensID inputs? | `similarity/body.f32` with primary, associated and verified paired inputs |
| 3 | Were all requested pairs checked? | `pairs.jsonl` includes every labelled same-group and different-group pair. Missing scores remain unknown. |
| 4 | What changed between decisions? | `decisions.jsonl` includes checkpoints, changed proofs, previous attempts and current rows. |
| 5 | Which references or aliases supported the decision? | `decisions.jsonl` includes medoids, witness lists and alias edges. `catalogue.json` records current reference banks. |
| 6 | Which rival was strongest? | `similarity/face.jsonl` and `similarity/body.jsonl` rank owners by mean cosine over selected anchors, excluding the query cue. Original recorded rivals are in the decision history. |
| 7 | When did an observation acquire or lose an owner? | Checkpoint assignments in `decisions.jsonl`, using the column order in `summary.decision_history` |
| 8 | Can matching be rebuilt offline? | Private `replay/measurements.jsonl` and the CPU replay command below |
| 9 | Which RF-DETR proposals competed? | `inference.jsonl` includes measured proposal pools, scores and selection flags. |
| 10 | How did mask cleanup change the region? | Mask events include raw input, clipping when used, component selection, cleanup and result. |
| 11 | Did the projected body fit? | Recorded mesh events include screen triangles, silhouette and joint alignment when measured. |
| 12 | Which pose alternatives were evaluated? | Pose events include raw and filtered points, scores and available visibility signals. |
| 13 | How did other face and pose pairings compare? | `relations.jsonl` includes all face–pose combinations, selected links, landmark coverage, nose error and overlap. |
| 14 | Which masks contain each joint? | `joints` maps each pose to per-mask COCO17 membership, with null for missing evidence. |
| 15 | Does input selection affect body similarity? | `body-variants.jsonl` compares full, validated and exclusive inputs on the same pose. Missing support stays explicit. |
| 16 | What happens across neighbouring cues? | `temporal` in `relations.jsonl` links alternatives between consecutive nonempty cues, including gaps and displacement. |
| 17 | Did refinement run out of retries? | `inference.jsonl` interleaves attempts and skipped budget requests with remaining allowance. |
| 18 | Why was Kim unavailable? | `kim.jsonl` distinguishes disabled, absent, invalid and unavailable measurements, including mask and retry evidence. |
| 19 | Does a single observation change the outcome? | `withdrawals.jsonl` reports co-presence conflicts. Rankings show sensitivity to extreme references. Replay can withdraw each measurement separately. |
| 20 | Which stage changes membership? | Replay with `--ablate` starts a fresh rebuild for each registered omission. Check visits to tell whether a stage ran. |
| 21 | Which stages used the time? | `profile.json` reports retained pipeline and rebuild counters, time and worker totals. Nested timings can overlap. |
| 22 | When were models loaded and memory used? | The profile timeline lists measured loads and residency transitions plus sampled RAM and available GPU gauges. Missing sensors stay absent. |
| 23 | What configuration was active? | `config/facial_recognition.yml` and `config/facial_recognition_execution.yml` use public v2 units. `effective.json` also covers retained run settings when available. |
| 24 | What improved since the previous report? | Optional `comparison.json` records assignment changes, frozen controls, collisions, abstentions, configuration changes and comparable deltas. |

## Interpreting the measurements

For each matrix, use the index's row order and dimension `n`. The diagonal is 1. For zero-based `i < j`, read a little-endian float32 at byte offset `4 * (i * (2*n - i - 1) // 2 + j - i - 1)`. The other half is symmetric. Each matrix needs `2*n*(n-1)` bytes before compression. The exporter checks the rebuild memory and replay snapshot budgets. Reduce the scene selection if a budget is exceeded. A missing matrix means no usable inputs for that modality.

Inference masks use cue-local indices. Expand alternating background and foreground run lengths into row-major arrays using each mask's height and width. A mesh silhouette can have a lower resolution than the cue. Triangles are sampled for display, up to 6,000 per fit. See `origin` and `same_run` for a capture reused from the identical scan. Empty histories, truncated events and reused jobs limit what can be inferred. Retaining traces can increase database size substantially.

The comparison keeps the older labels fixed. It uses stable IDs within an unchanged scan or a unique location match. Ambiguous correspondences and changes in Kim evidence are unverified. A lost assignment does not count as a corrected exclusion. Different scene coverage suppresses numeric deltas. A change to the requested groups suppresses group deltas. Group controls measure the labelled sample only.

## Private CPU replay

Use the repository environment and a trusted private export. The importer validates the measurement digest and creates a disposable database. It never writes to the original database. The selected scans must be complete, current and compatible with the loaded collection policy.

```powershell
python -m benchmarks.replay_fragmentation private-replay.zip --timeline
python -m benchmarks.replay_fragmentation private-replay.zip --omit hybrid --omit global_view_merge
python -m benchmarks.replay_fragmentation private-replay.zip --ablate
```

Use `--without OBSERVATION` with an observation key from `observations.jsonl`. Repeat it for independent trials. `--leave-one-out` runs one rebuild for every measurement and can be very expensive. Each withdrawal also removes its dependent projections. Upstream detections, quality and remaining input vectors stay fixed. The collateral counts exclude the withdrawn row itself.

Compare `recorded` with `baseline` before interpreting interventions. Replay starts from selected measurements in an empty catalogue. External references, earlier aliases, publication state and prior labels are absent. The report counts known labelled references outside the selection. Other changes can also affect the cold rebuild. Trials compare against the cold baseline, so a change from the recorded result alone cannot establish its cause.

### Isolating a body rebuild

When the archive contains a complete decision history, run
`python -m benchmarks.replay_body_checkpoint private-replay.zip` to hold the
recorded face decisions fixed and recompute body assignment, global reconciliation
and recovery. The command restores the `before_body` face roles and withheld
recovery references. It ignores later decisions. It cannot verify the face
clustering stage or reconstruct prior alias proofs and external references.
Missing or truncated checkpoints stop this comparison.

Both benchmarks use Solver Builder labels only to evaluate the result. Inspect
`controls` alongside `excess`, `missing` and `mixed`. The counters include
labelled coverage, scene exclusions and cast limits. Observation exclusions
count each physical sample once even when both its face and body are present.
An unassigned sample is distinct from a missing input, an unresolved target
group and a positive match to another group. Keep benchmark output private.

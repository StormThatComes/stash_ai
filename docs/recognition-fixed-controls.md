# Fixed recognition controls

Use a reference ZIP with the original split labels. Keep the ZIP local.

```sh
python -m benchmarks.compare_fragmentation before.zip after.zip --fixed-controls
python -m benchmarks.recognition_ab --controls before.zip compare trials
```

A split is scored only when distinct physical locations have unique matches by scene, cue, timestamp, kind and face size or body dimensions. A changed KIM measurement, absent row, duplicate match or missing owner is reported separately. A verified collision between two members is still a failure if another member cannot be scored. The location check is a proxy for physical identity. Review the underlying frames before changing thresholds.

The existing full-plan check still requires matching labels. Do not combine changed plans into an aggregate accuracy delta. Compare cold runs with cold runs and warm repeats with warm repeats using separate stores per variant. Check the stage counters before attributing elapsed time to a policy change. The comparison flags missing stages and absolute hit-rate differences of at least ten percentage points. Rebuild modes are separate from inference cache state.

## Checking a group before merging

Open **Shared cues & ownership** in Solver Builder. Inspect each highlighted row with Enter or a double click. Review both bodies or faces in a shared cue before changing exclusions. An audit warning alone never edits a label.

Run `python -m benchmarks.builder_review before.zip after.zip` to compare the same unambiguous observations across exports. The excess counts sum the additional owners per original group. Check ambiguous mappings, moves outside the most frequent successor group and repeated assignments at the same cue separately. An owner or group change requires human review.

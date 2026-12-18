# Comparing contact evidence

Keep a private copy of the input database and Solver Builder plan. Restore the same snapshot before testing each variant. Keep the scene list, source media and model versions fixed.

Run `python -m benchmarks.compare_fragmentation before.zip after.zip` with local fragmentation exports. One archive prints the baseline. Two print candidate minus baseline when label locations agree. The check compares performer groups, exclusions, split endpoints, cue numbers and cast limits. It cannot verify identical pixels or distinguish two detections of the same kind at one cue. Check those manually in Inspect.

Count a cue once when either channel has a member. Review other_body_same_owner with both bodies visible. A zero mask fraction is a measurement. Missing measurements stay unknown. A temporal conflict can coexist with a local mask veto. Keep the same random review sample and a separate list of high-risk cases. Compare recovered correct assignments and owner swaps, not just fewer withheld rows.

## Calibrating attachments

Run `python -m benchmarks.contact_calibration report.zip --controls 2` and inspect the first cases, the extended review queue and the repeatable sample per control reason. Review unmeasured geometry and disputed ownership separately. Attached observations have their own category.

Supply a local JSON object mapping exported observation IDs to `correct`, `wrong` or `uncertain` with `--labels labels.json`. This labels the proposed face-to-body link. Unreviewed cases do not receive a verdict. The command never modifies a plan.

A corroborated shoulder mismatch or light non-edge contact can only produce an auxiliary attachment. Review the calibration blockers, competing heads, independent neighbouring evidence and final occupancy together.

## Direct body claims next to a conflict

An anonymous track can retain direct frozen-bank claims after another cue
loses its inferred owner to a co-presence conflict. The adjacent run of
direct claims for that same owner must still pass the fragment test with
independent local observations. Cuts, missing cues, a different owner or a
different assignment route end the run. A bank with many reference samples
does not by itself establish local continuity.

Inspect `claim_review` in the fragmentation export. `bank_rechecked` keeps
the direct score and witnesses. `bank_lost_local_support` withholds the
assignment and keeps its comparison in the prior attempts. This review
cannot switch the owner or restore a vetoed observation.

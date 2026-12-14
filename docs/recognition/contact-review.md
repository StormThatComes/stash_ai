# Comparing contact evidence

Keep a private copy of the input database and Solver Builder plan. Restore the same snapshot before testing each variant. Keep the scene list, source media and model versions fixed.

Run `python -m benchmarks.compare_fragmentation before.zip after.zip` with local fragmentation exports. One archive prints the baseline. Two print candidate minus baseline when label locations agree. The check compares performer groups, exclusions, split endpoints, cue numbers and cast limits. It cannot verify identical pixels or distinguish two detections of the same kind at one cue. Check those manually in Inspect.

Count a cue once when either channel has a member. Review other_body_same_owner with both bodies visible. A zero mask fraction is a measurement. Missing measurements stay unknown. A temporal conflict can coexist with a local mask veto. Keep the same random review sample and a separate list of high-risk cases. Compare recovered correct assignments and owner swaps, not just fewer withheld rows.

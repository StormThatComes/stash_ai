# Audit a minimum-only veto

Run the following command with the export and the database from the same collection.

```sh
python -m benchmarks.replay_body_minimum REPORT.zip --config POLICY.yml --database DB
```

Allow enough temporary space for a SQLite backup. The source opens in read-only mode.
The command plans each scene with the current policy and repeats it once per distinct
weakest witness with that body barred from voting. It keeps face evidence and reruns
cue arbitration. It does not publish memberships or change thresholds.

Each trial reports the weak witness under its report alias. Recovered cues require an
auxiliary assignment to the original candidate. Eligibility also requires independent
contradiction, support from three shots, stable threshold checks in both orders, no
new simultaneous claims and no loss or redirection of accepted observations.
Different trials can cover the same cue. Compare sets when aggregating results.

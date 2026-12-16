# Foreground owner audit

With `body.collection.foreground_probe: audit`, a fresh collection can compare
the same body against frozen local face-seeded body modes using both a full
and a foreground input. An already masked input gets a full-crop challenge.
A full input uses the supported, eroded, unshared interior. This diagnostic
also samples query-only crops, crowded face links and poses missing the head.

Read `decision.owner_probe` in the fragmentation export. Each side lists the
highest body-only mean, the owner and nearest rival, and their margin.
A missing rival has no margin. The audit excludes the same cue and duplicate
pixels, applies the mixed-domain penalty and keeps the reference modes fixed.
It does not replay face vetoes, mode admission or subsequent assignment.
A change is a review signal only.

Alternate vectors live only inside the current run. The buffer takes at most
one eighth of the reference budget up to 64 MiB. Entries require the original
observation and embedding to match. Evicted, reused or unmeasurable crops can
lack an owner comparison. Neither alternate vectors nor images enter the
fragmentation report. A cached plan may show results of the original audit.

Use a matching fragmentation archive and optional profile from the same run.

```sh
python -m benchmarks.owner_audit fragmentation.zip --profile run.json
```

The summary counts each exclusion once, even when it also includes a face.
It separates unchanged owners, changes, unavailable comparisons and ambiguous
links. The profile measures the whole run. The two timing scopes can overlap,
so keep them separate. Older exports lack owner rankings and are reported as
`not_compared`.

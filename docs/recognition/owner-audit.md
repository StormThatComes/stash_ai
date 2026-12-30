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
A change can withhold an auxiliary frozen bank claim only when both margins
exceed 0.05 and the alternate input is reproducible. It never flips the owner.
Independently, bank scores below 0.075 with an unresolved partner or box
overlap of at least 0.50 are withheld. Other observations at the cue survive.
Inspect exposes the reason and the previous bank attempt.

Schema 19 stores the alternate VTT feature and a digest of its primary
feature in a private child row (16 KiB plus 32 bytes before SQLite overhead).
Deleting the observation removes the pair. Audit mode uses a new collection
contract, requiring a fresh VTT scan. Missing pairs cannot trigger the
disagreement rule. Standard and Extended omit raw embeddings. Private
[Replay exports](builder-export.md) can retain the verified alternate
embedding. All three modes omit the input images.
The optional run-local audit buffer alone cannot trigger abstention.

Use a matching fragmentation archive and optional profile from the same run.

```sh
python -m benchmarks.owner_audit fragmentation.zip --profile run.json
```

The summary counts each exclusion once, even when it also includes a face.
It separates unchanged owners, changes, unavailable comparisons and ambiguous
links. The profile measures the whole run. The two timing scopes can overlap,
so keep them separate. Older exports lack owner rankings and are reported as
`not_compared`.

### Retained inputs and upgrade to schema 20

Opening the recognition database for a run upgrades older databases inside a
transaction. Back up the database before upgrading if you need to open it again
with an older installation. The first rebuild refreshes cached input signatures
and body decisions. Existing masks, alternate vectors, assignments and installation
IDs are preserved. The upgrade itself does not run an encoder.

A change to stored masks or paired inputs invalidates affected plans even when
the primary vector is unchanged. Checkpoints compare the retained bytes as well
as the observation IDs. Moving a body record between scans via SQLite REPLACE
invalidates both addresses. Extra variants never count as additional observations.

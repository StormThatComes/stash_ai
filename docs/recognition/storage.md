# Recognition state and maintenance

[Documentation index](../README.md) · [Recognition workflow](../facial-recognition.md)

- [Schema and backups](#schema-and-backups)
- [Internal media and state](#internal-media-and-state)
- [Recognition database status and VACUUM](#recognition-database-status-and-vacuum)
- [Recognition evidence retention](#recognition-evidence-retention)
- [Orphan cleanup and switching recognition models](#orphan-cleanup-and-switching-recognition-models)

## Schema and backups

One face SQLite stores model/scan provenance, detections, normalized embeddings,
bounded crop BLOBs, accepted identities, Stash ownership/bindings, candidate
portraits, mutation records, progress and run history. Its independent schema
refuses tag/history/foreign databases and hard-linked aliases. Internal backup
uses SQLite's consistent backup API; no result/history/image sidecars are needed.
The source connection must have no active transaction before backup; callers
must explicitly commit or roll back first. Backups publish a complete staged
file exclusively and preserve any existing destination. A setup failure removes
the owned staging file; a process crash can leave a hidden staging file.

Opening state validates column defaults, required constraints and the installation
identity before migration or interrupted-run recovery. Unknown triggers and views
are refused. Close the SQLite owner on its creating thread: a rejected close or
a failed close that leaves SQLite live retains the writer lock.
Writer initialization upgrades supported schemas v1–v10 atomically to v11.
Existing observations, IDs, performer bindings, merge aliases, support and history
are preserved. Schema validation rejects incomplete or foreign databases before
migration. Read-only maintenance never performs this upgrade.
After acquiring this database's exclusive writer lock, a new owner marks prior
`running` recognition histories interrupted regardless of instance scope or
selected scene order. Their saved summaries/progress and pending or unknown
Stash intents remain intact. Runs started by the current owner are left active;
another writer cannot acquire the database while that owner holds it.

## Internal media and state

Each media acquisition has one elapsed budget covering redirects, headers and
body reads, including trickling responses. The video bridge shares one budget
across its seeks and cancels owned socket reads when closed. GraphQL mutations
also use one bounded attempt: expiry before dispatch is a known failed write;
after possible dispatch it is unknown and requires fresh-state reconciliation.
No elapsed timeout automatically retries a mutation. Owned HTTP workers have
shared bounded capacity; expired results cannot authorize subsequent writes.
Stored source URLs omit username/password userinfo, queries and fragments.
Recognition diagnostic URLs use the same sanitized source identity; authentication
still uses the original request/header path. Selected cached metadata and copied
retry-error snapshots are sanitized without reloading models or rewriting images.

Each selected scene verifies the VTT/sprite content before reusing observations.
The sprite cache keeps at most two active sheets. Completed cue checkpoints
survive an interrupted inference; incomplete
scans cannot publish identities. Partial sampling and rejected/no-face outcomes
remain explicit coverage information, not proof that a person is absent.

The detector and recognizer are initialized lazily and shared across VTT scenes.
By default, after VTT collection finishes, recognition closes the face, visibility,
person/pose and SapiensID models before identity rebuild and Stash publication.
ONNX sessions are released, Python garbage is collected, and unused PyTorch CUDA
cache is returned. Portraits lazily reload only the models they need. A fully
cached run does not load inference models just for cleanup. An inference failure
discards the failed backend so a later scene can initialize a fresh instance.

## Recognition database status and VACUUM

These offline commands operate on the **whole recognition database**, across
all scopes and model namespaces. They never contact Stash or load models:

```powershell
# Health, all table/index sizes, total disk use and estimated space savings
python .\stash_ai.py recognition db-status

# Preview without compacting
python .\stash_ai.py recognition db-vacuum --dry-run

# Execute VACUUM and report before/after disk use and actual savings
python .\stash_ai.py recognition db-vacuum

# An explicit database, or select storage.database using --face-config
python .\stash_ai.py recognition db-status --faces-db D:\stash\faces_state.sqlite3 --json
```

`db-report` and `db-compact` are aliases for `db-status` and `db-vacuum`,
matching the tagger's maintenance terminology. Both commands accept
`--face-config`, `--faces-db`, `--json` and `--progress-style off`.
The destination defaults to `storage.database` in the current recognition YAML.
The database must already exist; maintenance never initializes or migrates it.

Status includes SQLite/schema versions, `quick_check`, row counts and a table
ranking by occupied bytes. With SQLite's [dbstat](https://www.sqlite.org/dbstat.html)
extension, each table has separate data and index sizes (including overflow
pages and automatic indexes), their combined size, and unused bytes inside
occupied pages. Table/index totals, schema/other pages and freelist pages account
for the logical allocated database size. Physical disk totals separately include
the main file, WAL, SHM and rollback journal; WAL bytes are not allocated database
pages and must not be counted twice. Disposable media/cache companion databases are
outside this command's scope. Physical file sizes can change during a concurrent
writer, while SQL measurements belong to one consistent read snapshot.

Some SQLite builds lack `dbstat`. In that case the report explicitly marks
physical per-table sizes as unavailable and ranks tables by logical value bytes:
actual BLOB/UTF-8 lengths, with numbers measured in text form. This fallback
excludes indexes and SQLite overhead; it is **not a physical size estimate**.
Whole-database sizes, freelist estimates, row counts and VACUUM remain available.

The conservative VACUUM estimate is `freelist_count * page_size`. Unused bytes
inside occupied pages are shown separately, without promising that all can be
reclaimed. [VACUUM](https://www.sqlite.org/lang_vacuum.html) can also repack those
pages, so actual savings can differ. The final report measures total disk use
before/after; JSON additionally separates the logical allocated-byte reduction.
An active WAL can make disk savings differ from the main-file reduction.

VACUUM uses recognition's existing exclusive writer lock, validates the database
before and after, checks temporary disk headroom (up to twice the logical/main
database size plus existing WAL and 16 MiB), and checkpoints/truncates WAL.
Another recognition writer or a busy pre-VACUUM WAL checkpoint causes a refusal.
Afterward, health, table row counts and aggregate states are verified. It retains
all evidence, embeddings, crops, IDs, bindings, pending/unknown publications and
history; even stale `running` history rows are left unchanged. It does not invoke
the normal database opener's orphan recovery. Supported old schemas are compacted
in place without an upgrade. Status and `--dry-run` do not acquire the writer lock.
Progress reports the current phase and elapsed time; SQLite does not expose an
exact VACUUM completion percentage.

## Recognition evidence retention

Changing detection settings creates a new immutable scan. Person/pose settings
can also create multiple SapiensID contracts inside the same scan. Retention
limits obsolete evidence without deleting identity labels or Stash performers:

```powershell
# Read-only preview for the model and detection policy in the selected YAML
python .\stash_ai.py recognition db-prune --face-config facial_recognition.yml
# Apply a freshly recomputed plan under the exclusive recognition writer lock
python .\stash_ai.py recognition db-prune --face-config facial_recognition.yml --apply
# Optionally limit the operation; --scene-id is repeatable
python .\stash_ai.py recognition db-prune --scene-id 123 --scope YOUR_STASH_SCOPE --json
# Reclaim physical free pages separately, after checking the pruning report
python .\stash_ai.py recognition db-vacuum
```

`db-prune` defaults to preview; `--dry-run` is an explicit alias for that mode.
It accepts `--faces-db`, `--face-config`, `--scope`, `--scene-id`, `--json` and
`--progress-style`. It never contacts Stash or loads inference models. It requires
the current schema; it does not migrate an old database or recover run history.
The configured model namespace is the boundary, across all scopes unless limited.
A different active detection policy is reported as blocked, not silently pruned.

```yaml
version: 2
storage:
  retention:
    auto_prune: true
    keep_previous_scans: 1
    keep_previous_person_contracts: 1
    prune_obsolete_crops: true
```

Automatic pruning is **opt-in** (default `false`). It runs only after a fully
successful `recognition run`, including resource cleanup and finalized history,
and only for its selected scenes. Portrait-only commands, failed/partial runs,
and interrupted runs do not authorize pruning. The result is printed and saved
as the run's `retention` progress record. A maintenance failure is reported without
undoing completed recognition/publication work.

Automatic retention has its own `Recognition auto prune` phase. Its main bar
tracks planning, pruning and commit (3 steps); 100% is reached only after the
transaction is committed. A detail row counts inspected scenes/contracts or
completed deletion statements, while the status names the active operation
(including reference checks, crop clearing, commit and rollback). These are
work counters, not a percentage of database bytes or a guaranteed time estimate.
Redirected runs keep emitting the recognition heartbeat during long SQLite
operations. `--progress-style off` and `db-prune --json` remain quiet.

During planning the overall bar stays at `0/3` until the complete plan is ready.
JSON reference checks show a separate `Inspect references: table.column` bar
with completed/total source records, updated every 256 records. The planner
visits source documents in row order and looks up referenced observations by
their indexed IDs, avoiding repeated JSON traversal for every possible target.
References from other scenes/scopes are still checked before evidence is removed.

The active scan plus one previous complete scan are retained by default. Within
eligible retained scans, the configured complete person/body contract plus one
previous contract are retained. Counts can be set from 0 to 100. These are
retention targets, not hard database-size limits: incomplete scans, remembered
head creation markers, original identity ownership, memberships, merge support,
and SQL/JSON audit references can keep additional evidence. An active scan needs
a successful rebuild run before it may supersede older scans; unresolved
publications and queued scene reconciliation block the entire scene.

Unreferenced obsolete scans/contracts are removed. Identity-pinned old evidence
keeps its numerical vectors, geometry and origin bindings. With
`prune_obsolete_crops: true`, unnecessary image BLOBs may be cleared while current
membership/portrait/publication images remain protected. Retention does not alter
people, origins, memberships, merges, publications or run history. Shared matching
thumbnails are removed only when their deleted observations leave no references.

Within an obsolete body collection variant, only the individually referenced
observations are pinned. Unreferenced peers are deleted even when they share the
same cue or contract. Retention atomically removes that variant's completed-cue
markers, so its surviving audit references cannot masquerade as a complete
collection. Selecting it again requires recollection. Retired fragments remain
eligible for cleanup if their final references disappear; genuinely interrupted
collection attempts remain protected for resume. The configured previous-variant
allowance and opt-in `auto_prune` setting still apply.

Returning to a completely removed variant requires detection again. Returning
to an intact archived variant reuses its numerical evidence and restores missing crops
from verified VTT input without model inference. Until then, historical image
exports may report missing crops. Active and retained previous variants keep
their images. Existing body-crop retention and byte limits still apply.

The report separates deleted rows from cleared crops, lists scan protection
reasons, and estimates removed **logical evidence payload bytes**. It excludes
indexes, bookkeeping and page fragmentation, so it is not a promise of physical
file savings. Freed SQLite pages can be reused by subsequent writes; run
`db-vacuum` separately to shrink the file. Retention preserves additional pinned
history, and does not deduplicate active crop BLOBs or impose a hard disk quota.

## Orphan cleanup and switching recognition models

`recognition run` now permits other recognizer namespaces to have published
profiles. For **successfully rebuilt, selected scenes only**, publication attaches
the current recognizer's identities and detaches verified recognition-owned
performer links from *other* model namespaces. Old performer profiles, portraits,
local face evidence and links on unselected/failed scenes are retained. Existing
manual (non-recognition-owned) performers remain attached. Unlike ordinary
same-model stale-link cleanup, even a manually added association to an owned
**other-model** performer is detached for selected scenes. Ambiguous ownership or
uncertain unlink results fail the selected scene's publication rather than blindly
removing unrelated links. `recognition portraits` does not change scene links.

### Default cleanup

Select the latest complete face database. The default preview and apply both
look for local orphans and exact duplicates from **all** other recognition
installations. No old UUID is needed. The preview prints the selected file,
installation UUID and both Stash IDs for each exact duplicate. Add
`--progress-style verbose` to see individual orphan IDs and protection reasons.

```powershell
python stash_ai.py recognition cleanup --faces-db faces_state.sqlite3 --no-history
python stash_ai.py recognition cleanup --faces-db faces_state.sqlite3 --apply
```

A new face database generates a new installation UUID. Running recognition on
the same Stash scenes can publish a second profile with an identical portrait
and scene links, even when both UUIDs differ. In
`stash-ai-recognition:<installation>:<person>` the first UUID identifies the
database. A relative `storage.database` path resolves beside the face YAML.
Keep the same database path across configurations.

| Selection | Local orphans | Exact copies from other databases | Other generated profiles from other databases |
| --- | --- | --- | --- |
| Default | Remove | Remove | Keep |
| `--orphans-only` | Remove | Keep | Keep |
| `--duplicates-from UUID` | Keep | Remove only from the selected installation | Keep |
| `--keep-current` | Keep | Remove | Remove |

All removals require `--apply`. Choose at most one selection flag. If another
database still publishes to this server, use `--orphans-only` or restrict duplicate
cleanup to a retired installation with `--duplicates-from UUID`. A different
database can still have local bindings to the profiles you delete.

Local orphan cleanup considers only profiles with recognition tokens from the
current installation. Any exact identity token still in this database protects
the profile even if the same Stash server now has a different URL. Numeric
performer IDs are server-local, so the binding check uses the configured Stash
URL. A stale copy of the database can lack recently created identities.

### Automatic duplicate checks

The command reads the entire recognition performer inventory before deleting
anything. All cross-installation removals require a single unique recognition
token, the generated name, the token alone in the details, no extra profile
metadata and no attached images or galleries. Mixed ownership, unmarked
profiles and current database bindings are protected.

For both default and `--duplicates-from` cleanup, these additional checks apply.

- Both live portraits must match a single acknowledged SHA-256 digest belonging
  to one published identity in the current database. Missing images, default
  avatars and visually similar re-encodings do not qualify.
- The retained token must uniquely identify the bound performer. Both full,
  nonempty sets of scene IDs must match. Recognition must manage every retained
  link with no pending synchronization for those scenes.

Cleanup rechecks both profiles, both portraits and the scene sets before deleting
the copy. It preserves the current performer, scene links and portrait. It never
merges profiles or copies metadata.

### After resetting the face database

Use `--keep-current` when the selected database is the only one whose published
results you want to keep on this server. It protects **every** profile bearing
its installation UUID, including historical profiles, other recognizers, profiles
without any scenes and even tokens absent from local identity rows. The last
run, software version and scan selection have no effect.

```powershell
python stash_ai.py recognition cleanup --faces-db faces_state.sqlite3 --keep-current --no-history
python stash_ai.py recognition cleanup --faces-db faces_state.sqlite3 --keep-current --apply
```

**This mode can remove unique results.** It deletes eligible profiles from all
other installations with all their scene associations and portraits, even when
the new database has no equivalent. It skips portrait comparisons entirely,
so a replaced portrait or a manually added scene link alone does not protect
a profile. The preview lists each candidate, installation and number of scenes.
Review the preview and back up Stash before applying.

If no unique local binding matches a live profile on this server, the preview
warns and apply refuses to delete. Check the selected file and `STASH_URL`.
For an intentional reset **before** the new database publishes any profiles,
add `--allow-empty-current` to `--keep-current --apply`. This can remove every
eligible old profile. The selected SQLite file must already have an installation
UUID, even with this override.

### Cleanup history and recovery

All modes require an existing database and run separately from `recognition run`.
They load no recognition models. Preview with `--no-history` opens SQLite
read-only and skips reconciliation. Ordinary previews and apply record counts
in the run history.

Cleanup journals the intent before dispatch. A failed final check marks the
operation `failed`. A later explicit apply inventories the profiles again.
A `pending` or `unknown` deletion stays blocked while the performer exists. When
a later cleanup observes its absence, the journal records `observed`. Avoid
concurrent edits because Stash can still change between the last check and
the delete request.

Schema 14 separates retained image payloads from frequently read face/body rows.
New crops use immutable SHA-256 addresses in `crop_payloads`; identical bytes are
stored once. Existing inline images remain readable and are relocated when their
scene is reused, without inference. Reports and portrait fallback resolve and
verify the address. Body projections keep their existing copy-on-write behavior.
Pruning collects unreferenced image payloads; reclaiming SQLite file space still
uses the explicit maintenance/VACUUM action.

Rebuilt durable candidates share policy and resource-admission documents in
`decision_contexts`. Reports expand the original document, and cache validation
compares the original limits. Schema migration creates the access paths without
rewriting all retained image data or starting a full VACUUM.

For libraries with millions of detections, `storage.crop_policy: selected` skips
JPEG/PNG encoding during collection while retaining the same embeddings,
geometry, raw pixel signatures and duplicate-evidence thumbnails. The default
`all` preserves fully offline image reports. Portrait selection can reconstruct
an omitted body crop from the verified VTT source without loading a model.
Switching back to `all` backfills missing crops when a scene is reused.

If a JPEG restored by an earlier release has stale encoding metadata, repair that
one observation using the sampling settings for its original scan. This works
across scan format versions and reads the verified VTT without running a model.

```powershell
python stash_ai.py recognition repair-face-crop --observation-id OBSERVATION_ID --face-config facial_recognition.yml
```

The command updates the existing retained JPEG and its encoding in the current
database schema. It keeps the original evidence digest used by older votes.
An omitted JPEG remains subject to the configured crop policy.

To reconstruct omitted or inconsistent face images for one identity report:

```powershell
python stash_ai.py recognition report-identity --performer-id 123 --output-dir report-123 --restore-crops
```

This flag reads the configured Stash instance. The report still leaves SQLite
unchanged. Reconstruction verifies the source scope, VTT fingerprint, cue and
any recorded raw pixel signature. Omitted face crops require a raw signature.
Offline reports mark omitted crops missing and explain when a retained JPEG
requires its verified VTT source.
A changed or unavailable source cannot substitute new pixels for old evidence.

Supplementary collection checkpoints completed cues together using
`execution.scan.checkpoint_cues` and the scan queue byte budget. If a later cue
fails, only earlier completely inferred cues are committed and reused on retry.


### Body quality masks

`storage.retain_body_masks` defaults to `true`. When recognition collects a body
observation with a validated SAM quality mask, it saves the crop-local mask as
a compressed 1-bit bitmap in `body_quality_masks`. Collection saves masks for
rejected observations as well as accepted ones, independently of crop retention
and encoder masking. Inspect Scene reads them when the Body mask layer is enabled.
Deleting a body observation also deletes its mask.

For an earlier run with a measured mask but no bitmap, run recognition for
the affected scene with this option enabled. The **Restore SAM body masks**
stage reuses the recorded positive and negative prompts on the verified VTT
cue. It saves the replay when the foreground area, body crop digest and masked
sharpness measurements agree. A mismatch is recorded once and the bitmap
stays absent. Cues with stored masks or no measured mask need no replay.

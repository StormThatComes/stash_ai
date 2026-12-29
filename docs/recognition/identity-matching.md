# Identity matching and references

[Documentation index](../README.md) · [Recognition workflow](../facial-recognition.md)

- [Recognition observation quality](#recognition-observation-quality)
- [Automatic identity policy](#automatic-identity-policy)

For day-to-day commands start with the [recognition guide](../facial-recognition.md).
This reference explains how retained observations become identities.

## Recognition observation quality

Detection quality gates run before embedding and grouping. They keep unreliable
profile/covered faces from seeding identity fragments without lowering matching,
ambiguity, cohesion or reflection-merge thresholds. Rejected observations retain
geometry, measured quality and a reason in SQLite, but no embedding/crop; they
cannot become reference samples, supply distinct-time support or support merges.
The run prints per-scene rejection counts, saves the reason breakdown in detection
progress, and includes `observations_rejected` in its summary, including reused scans.

| `face.quality` setting | Built-in default | Meaning |
| --- | ---: | --- |
| `min_face_pixels` | 32 | Minimum shorter face-box side in source pixels |
| `min_sharpness` | 10 | Minimum foreground directional reblur score (0–100); 0 disables; recalibrate old thresholds |
| `max_pose_deviation` | 0.50 | Maximum roll-invariant five-landmark pose proxy; threshold in `[0, 1]`; `null` disables this gate |
| `min_visible_face_fraction` | 0.80 | Minimum FaceOcc visible-face estimate in `[0, 1]`; 0 disables recognition segmentation |
| `faceocc_logit_threshold` | 0.0 | Strict per-pixel FaceOcc cutoff used for visible area and masked sharpness |
| `min_face_source_fraction` | 0.85 | Minimum fraction of the face ellipse inside the image for a FaceOcc measurement |
| `require_complete_face` | true | Reject face boxes extending beyond the source thumbnail |

The shipped [YAML template](../../facial_recognition.yml) can override these built-in
defaults; for example, its face visibility floor is 0.50. Existing local files
retain their configured values.

The pose gate also requires valid, ordered landmarks inside the face box. Its
dimensionless score combines nose/eye/mouth geometry; it is not an angle in degrees
or a calibrated head-pose measurement. Completeness checks image boundaries, not
semantic occlusion. Visibility uses the same fixed FaceOcc crop, ellipse and model
contract as portraits. It is an estimate, not an anatomical percentage; hair,
beards, glasses, pose and small thumbnails can affect it. These starting defaults
are not calibrated on the operator's library. Inspect rejected examples before
tightening them further; filtering can miss people seen only in difficult poses.

`pose_deviation` takes the larger of two proxies in a face-relative coordinate
frame: horizontal nose displacement from the eye midpoint divided by eye spacing,
and the nose's fractional eye-to-mouth height deviation from 0.5. Narrow profiles
retain the supported eye-to-mouth axis and a bounded eye-spacing denominator.
The profile fallback is selected using distances between landmarks, independent
of the detector box. Rotating the same points, including upside-down faces, does
not change the score; changing the nose/eye/mouth proportions still does.
`roll_deviation` remains a separate diagnostic and does not enter this threshold.
The score is not a 3D head angle or an occlusion measurement and can exceed 1
for severely inconsistent geometry. No additional model is loaded.

Pose records use `pose_contract: landmark-pose-frame-v4`. The previous frame
could switch when an axis-aligned detector box grew during rotation: a synthetic
narrow-eye example changed from 0.000 upright to 0.158 at 45 degrees. Both now
measure 0.000. The independent box-supported FaceOcc ROI is unchanged.
Face scan, quality-cache and portrait-policy versions force fresh evaluation.
Run recognition for affected scenes and refresh Inspect Scene; solver replay alone
cannot correct stored scalar measurements. Old pose contracts cannot supply
cross-policy references until those scenes are reprocessed. YAML thresholds
are unchanged; inspect the refreshed measurements before retuning them.

Recognition visibility is independent of `portraits.enabled` and
`portraits.weights.visibility`. When its threshold is positive, FaceOcc becomes
a required recognition asset. Missing/invalid assets or failed/invalid measurements
fail the scene without publishing its partial scan; completed cue checkpoints
remain resumable on a later explicit run. An unavailable measurement never counts
as an uncovered face. Size/geometry gates run before segmentation; masked sharpness is checked after it.
A lazy visibility model is reused within each active phase (or across phases in
`retain` mode); accepted VTT observations retain the raw measurement so portrait
ranking does not repeat it.
With `require_complete_face: false`, FaceOcc can measure a partial face when its
in-frame ellipse fraction reaches `min_face_source_fraction` (range 0–1).
Zero allows any nonempty source region and one requires the full ellipse.
The visibility score divides visible
source pixels by the full ellipse area, so missing pixels reduce the score.
A smaller in-frame area yields `face_visibility_unmeasurable`. The inspector
shows the geometry error and source coverage when available. With
`require_complete_face: true`, the scan rejects incomplete boxes before FaceOcc.

Fresh retained face JPEGs also obey `storage.max_crop_mb` (minimum 0.0009765625 MB).
Encoding starts at quality 90, then reduces JPEG quality and, if needed, dimensions
without upscaling. `crop_bounds` retains source coordinates; `crop_encoding`
records the actual JPEG quality, pixel size and downscaling. This applies even
when portrait publication is disabled; normal-budget JPEG bytes stay unchanged.
When a retained crop supplies a fallback portrait, its face box and landmarks
are mapped to the recorded encoded dimensions. Older full-size crops retain
their original coordinate contract.

Changing detection gates or the enabled visibility model contract starts a new
selected-scene scan, while preserving the recognizer namespace and existing
performer bindings. Unchanged completed scans reuse their decisions. Portrait-only
preferences still do not invalidate recognition scans, and imperfect portraits
remain eligible among accepted observations. Earlier raw scans and histories are
retained. The identity replay described below
replaces selected-scene memberships, so superseded/rejected selected samples no
longer remain in the active reference set. Published profiles are preserved for
stable labels and future splits; stale managed links are reconciled separately.

To explicitly restore the earlier size/sharpness-only observation policy:

```yaml
version: 2
face:
  quality:
    max_pose_deviation: null
    min_visible_face_fraction: 0
    require_complete_face: false
```

## Automatic identity policy

Every explicit `recognition run` prepares the complete selected evidence set before
publishing identities. It then replays grouping from an empty, temporary SQLite,
ordered by numeric scene ID, cue and detection ID. Previous people, memberships,
merge aliases and accumulated merge votes never seed this replay. Only the current
complete scan of each selected scene enters it; older detection policies and
superseded media cannot contribute duplicate observations.

The resulting partition is equivalent to a cold run of **the same selected scenes,
media, model and configuration**. Scene argument order and prior threshold changes
do not change that partition. `--all-scenes` supplies the library-wide input set;
`--scene-id` rebuilds only the indicated subset and does not promise a library-wide
repartition. Failed scenes remain untouched and the invocation reports partial
work; they are never treated as empty/no-person scenes.

Near-threshold or ambiguous matches are withheld. `matching.face.anchors.min_identity_support`
controls acceptance of a new group (default 1 distinct cue time in a scan).
`matching.face.cross_scene.min_merge_support` independently controls consolidation evidence
(default 3 distinct scene/time observations). Proofs accumulate across scenes
**inside the current replay**, are revalidated against its current representatives,
and are rebuilt when settings change. The same time in the same scene counts once,
even with duplicate detections. Historical `merge_support` rows remain as recovery
history but do not vote in a new replay.

Mean similarity must reach `match_threshold`; every bounded representative must
also pass `matching.face.cohesion_threshold`. The best and next coherent identity
compete even when the runner-up falls just below the match threshold. A-B and B-C
similarities cannot override incompatible A-C evidence. Possible reflections retain
the stronger `cooccurrence_merge_threshold` cross-sample requirement. These are
sampled similarity checks, not identity probabilities or universal accuracy claims.
Co-presence includes compatible observations withheld for ambiguous identity,
not just accepted memberships; increasing ambiguity cannot remove this safeguard.
Exact duplicate geometry/embeddings in one cue count as one physical observation.
Co-presence is contextual evidence, not an unconditional different-person rule:
strongly supported reflections may still merge. The matching-policy revision
replays grouping from cached embeddings without invalidating completed scans.

### Same-scene matching preference

After all selected scenes have completed ordinary matching and identity merges,
one final pass can attach borderline, withheld observations to a person already
strongly established in the **same Stash scene / VTT**. The defaults are:

```yaml
version: 2
matching:
  face:
    same_scene:
      match_bonus: 0.03
      min_support: 3
```

The bonus lowers **both** local thresholds: effective
`match_threshold = max(0, match_threshold - bonus)` and
`cohesion_threshold = max(0, cohesion_threshold - bonus)`. For example,
with 0.65 match, 0.60 cohesion and a 0.03 bonus, local checks require at least
0.62 mean and 0.57 minimum representative cosine similarity. The bonus accepts
0..0.10; zero disables both local passes. This adjusts thresholds, not
similarity scores or probabilities.

The first final pass attaches withheld observations only to a strictly established
person in the **same scene**. `same_scene_min_support` is the number of distinct
strictly accepted cue times establishing the local core (1..1000; default 3).
Duplicate cue times do not help. Core observations must remain unambiguous under
the original strict thresholds. The local check retains the original
`ambiguity_margin` and `cooccurrence_merge_threshold`; it checks competing
groups and cue peers using the same lowered local cohesion and match thresholds.

The second final pass can consolidate *existing distinct identities*, but only
when both have strictly accepted observations in the same scene, at least one
has `same_scene_min_support` independent cue times, and at least
`matching.face.cross_scene.min_merge_support` independent nominations from **that same scan**
pass both effective thresholds against all constituents. All original bounded
representatives remain frozen across local consolidations and selected scenes:
A-B and B-C cannot conceal an incompatible A-C endpoint. Distinct co-present
faces retain the original stronger reflection requirement. Attaching withheld
observations never creates local anchors or merge-support votes. Local mergers run
**after** strict replay, so they never loosen the matching of subsequent scenes.

Each weak attachment retains raw scores, strict-reference fingerprints and
supporting cue IDs/times in `same_scene_context`. Local consolidation records
`same_scene_merge` in the source candidates with threshold, support and
constituent evidence. The contextual stages expose scene/observation progress;
retuning replays cached embeddings without new inference. These are heuristic
thresholds, not accuracy guarantees, and a too-low local threshold can still
create false-positive identities.

### Retuning and stable performer labels

After the cold partition is complete, a separate one-to-one binding step assigns
historical person IDs to its groups. Original physical sample ownership is stored
in `identity_origins`, independently of the current partition. The oldest matching
identity wins a consolidation. If it splits, its largest overlapping piece retains
its ID, and historical retired profiles can reactivate for other pieces. IDs never
cause two cold groups to combine. Compatible unselected references can help reuse
an unambiguous historical label for a new scene; they do not seed grouping or alter
the selected partition. New groups with no suitable unused label receive new IDs.

Both stricter and looser `recognition`/`clustering` settings can therefore split,
join or withhold groups. Stored compatible embeddings are reused. Changing detection
settings creates current selected scans (and may require new inference); returning
to a compatible earlier scan reuses it. Selected old memberships are replaced in
one transaction, including when all current observations are rejected or withheld.
Unselected memberships, raw evidence and histories are preserved. Reference limits
are checked before the replacement commits; a failed replay leaves the previous
partition intact. No all-person distance matrix is allocated. The replay streams
embeddings into private in-memory SQLite without copying JPEGs; this scratch
is released on close, and the face SQLite remains the durable state. Replay pages
share the [rebuild memory budget](performance.md#replay-memory-and-checkpoints).
An unchanged selected input/policy/reference context reuses the committed partition.

### Reversible Stash synchronization

For each successfully rebuilt selected scene, current owned performers are resolved
and linked before stale application links are removed with `BulkSceneUpdateInput.performer_ids`
`ADD`/`REMOVE` operations. Unrelated performers and manual associations are preserved.
Only journaled application links to freshly verified owned profiles qualify for
removal. Future observed links preserve whether the application added them; a
pre-existing manual link is not adopted, and a manual re-addition after an
acknowledged removal is preserved. Legacy journaled links retain their recorded
application ownership when their history is unambiguous. A confirmed or observed
REMOVE in an older database may still have an active ADD record. If that performer
is present and the journal cannot establish a subsequent application ADD, recognition
preserves the relationship and records `unverified_add_after_unlink`. A new ADD
after observed absence establishes application ownership again when Stash
acknowledges it. If the application stops before dispatch or loses that response,
finding the performer present later preserves the relationship as externally owned.

The journal commits REMOVE confirmation and retirement of its ADD together.
If that transaction is interrupted, the ordinary pending-unlink check applies.
For scenes with more than 32 missing performers, each later ADD batch rechecks the
scene and its target profiles. A performer who appeared since the first read is
recorded as externally linked. A change made on the server between the final read
and the ADD request can still race with the application.

Names, notes, images, galleries and other manual metadata
are not transferred or deleted by consolidation.

Normal recognition no longer calls destructive `performerMerge`: inactive profiles
remain available so a later split can reuse their IDs and metadata. Equivalence to
a cold run concerns the grouping and managed selected-scene links, not deletion of
historical profiles or equality of numeric Stash IDs. `scene_links_removed` reports
confirmed stale-link removals. The `rebuild` history phase records the exact scan
selection and matching policy used for the partition.

Every ADD/REMOVE has an intent committed before dispatch and a fresh association
check. Lost removal acknowledgements are reconciled by observing absence. If the
performer remains linked, the unresolved operation blocks replacement writes and
is not blindly retried, including after another threshold change. Ownership edits
also withhold synchronization rather than unlinking a manually edited profile.
Metadata/portrait selection runs only after binding; a historical portrait that
lost its supporting membership cannot outrank a current eligible face simply
because its saved quality score was higher.

Legacy destructive merges remain in the recovery journal. An uncertain legacy
merge touching selected people must first be confirmed by its carried marker,
both ownership tokens and disappearance of the source; otherwise the selection
is withheld. Already deleted legacy profiles cannot regain their old Stash IDs:
a split allocates a separate owned profile rather than treating an inherited source
token on the old survivor as a new binding. Unrelated pending legacy merges are not
resumed by a selected-scene run.

Older YAML `recognition.min_support` remains a deprecated compatibility alias for
both support minimums; remove it before specifying either split key.

| Setting | Effect on merging |
| --- | --- |
| `matching.face.match_threshold` | Minimum mean match to each endpoint and mean cross-group similarity. |
| `matching.face.anchors.min_identity_support` | Minimum distinct cue times to accept a new person (default 1). |
| `matching.face.cross_scene.min_merge_support` | Minimum supporting (scene, cue-time) observations across selected scans (default 3). |
| `matching.face.ambiguity_margin` | Withholds competing assignments; cannot relax merge evidence requirements. |
| `matching.face.cohesion_threshold` | Minimum representative similarity, including cross-group comparisons. |
| `matching.face.same_scene.match_bonus` | Local match + cohesion threshold reduction for withheld assignment and supported same-scene identity merges (default 0.03; 0 disables; range 0..0.10). |
| `matching.face.same_scene.min_support` | Strong independent cue times in that scene before the bonus applies (default 3; range 1..1000). |
| `matching.face.samples.references.max_samples_per_person` | Bounds each group's retained representatives and the final survivor's lookup sample. |
| `matching.face.samples.references.max_people_per_lookup` | Caps active compatible identities, including provisional groups; aliases are excluded. |
| `matching.face.samples.references.max_reference_mb` | Caps the bounded reference vectors; exceeding it rolls back that scene's matching and local merges. |

### Pose-aware anchor and auxiliary matching

By default, older local YAML configurations omit `matching.face.anchors.quality.max_pose_deviation`
(`null`), preserving their established matching behavior. The distributed example
YAML opts in at `0.40`; this is **not a yaw angle** or a calibrated reliability
threshold. It is the existing normalized five-landmark `pose_deviation` score.
Measure rejections and fragmentation on real VTT observations before tuning.

For a measured shorter face-box side **below 32 source pixels**, the enabled
anchor pose limit is additionally capped by
`matching.face.anchors.quality.small_face_max_pose_deviation` (default `0.50`).
The stricter limit wins. Exactly 32 px uses the regular limit. Set the extra
cap to `null` to reproduce the single-limit policy. Disabling the regular anchor
pose gate also disables the extra cap. The extra check runs during matching.
It leaves detection and auxiliary eligibility unchanged. Replay retained
scans to compare strict reference counts and scene coverage.

When both limits are enabled, `matching.face.anchors.quality.max_pose_deviation` must be at
most `face.quality.max_pose_deviation`: the detection limit is the outer hard gate.
For example, 0.20/0.50 admits quality-qualified samples through 0.50 while only
those through 0.20 become anchors; values between are auxiliary. Equal limits
are valid but leave no pose-based auxiliary interval.

With the gate enabled, retained non-rejected observations at or below the configured
anchor limit are eligible to create identities, serve as bounded reference samples,
and support strict or same-scene identity merges. Higher-pose observations remain
`auxiliary`: they cannot create new people, increase anchor references or nominate
merges. After the strict cold replay and same-scene pass finish, auxiliary faces
may attach to already established groups using unchanged cosine match, cohesion,
ambiguity and co-presence checks. `matching.face.auxiliary.enabled: false` withholds
all auxiliary observations. `matching.face.auxiliary.min_support` counts independent
(scene, timestamp) observations assigned to the same anchor identity. Observations
with missing or invalid pose measurements are auxiliary when the gate is enabled.

Rebuild copies retained pose quality alongside embeddings to its RAM database, so
retuning this gate invalidates identity matching but does **not** re-run YuNet or
AuraFace on scans whose detection policy and media have not changed. Profile-only
people may remain deliberately unpublished. Portrait ranking is independent of
this identity-evidence policy.

### Cross-scene provisional identity confirmation

`matching.face.cross_scene.provisional: true` opts into a post-strict-replay
pass. It can attach a withheld `candidate_group` to an existing, strictly
confirmed identity from **another** selected scene if all samples meet the
normal (not discounted) match, cohesion and ambiguity thresholds, with
co-presence protection. It can also combine unconfirmed anchors from different
scenes only with mutually unambiguous, complete-link pairwise agreement and
at least `min_identity_support` distinct (scan, time) cues. Same-scene-only
singletons remain withheld. A new provisional match cannot train further
matches or merge any existing published identities in that replay. The
bundled YAML opts in; the default for custom configurations is off.

For a new pair of single face anchors from two selected scenes, require at
least the configured face match threshold plus twice the ambiguity margin
(capped at 1) and the configured cohesion floor. The higher same-cue
reflection threshold can be set aside only for two complete, aligned faces
whose landmarks are inside valid face boxes. Both must have different
canonical pixel fingerprints and different VTT sheet digest and rectangle
combinations. Renaming a scene or changing the clock adds no evidence.
Both anchors must also clear the same-cue competition check against either
view, including unassigned detections. Without that proof the old stronger
floor still applies. The existing `cross_scene_provisional` proof records the
effective threshold, the reflection threshold and `independent_face_pixels`
when this rule succeeds. No face model or detection threshold changes.

For targeted offline diagnostics:

```bash
python stash_ai.py recognition report --scene-id 1 --compare-scene-id 2 --face-config facial_recognition.yml --output comparison.json
```

The `cross_scene_comparisons` section includes numeric scores against confirmed
performers as well as the highest-scoring **withheld-to-withheld anchor pairs**
across the two scenes. All data comes from retained embeddings, no rescan or
inference, and the report never modifies SQLite. High scores are hypotheses,
not automatic merge authorization. `multi_view_diagnostics` groups stored
view-stage exclusion reasons by scene; `not_evaluated` is reported separately.

### Verified contextual view enrichment

`matching.face.views.context_view_enrichment: true` is optional (off by default,
enabled in the bundled YAML). A `same_scene_identity` observation may
enrich a confirmed anchor's view collection **only** if its similarity to
an already frozen strict view medoid is at least `view_match_threshold`,
its pose hint agrees, and at least two independent contextual cues pass
complete-link `view_cohesion_threshold`. It cannot create a core, change
strict references or be used as a merge nomination. The augmented prototype
is frozen before withheld observations are retried, so matches cannot
bootstrap further matches in the same rebuild.

### Supported anchor subclusters for same-scene context

`matching.face.views.anchor_view_matching: true` opts in to **strict-core anchor
view matching**. This is separate from the auxiliary multi-view pass. After
ordinary strict matching and same-scene merge handling, accepted anchor
observations (`known_identity` or `candidate_group` only) are grouped
into frozen, complete-link appearance subclusters, scoped to the selected
scene and identity. Each subcluster requires at least the larger of
`view_min_support` and `same_scene_min_support` distinct (scan, seconds)
cues. Duplicate cue detections never manufacture support. Supported anchor
medoids do not create identities or participate in merge nominations.

Previously withheld *anchor* observations with reason
`insufficient_match_or_cohesion` may attach to one confirmed same-scene view
when matching exceeds both `matching.face.match_threshold` and
`view_match_threshold`, identity-level ambiguity meets the stronger margin,
the pose hint agrees. Confirmed views can match observations anywhere
within the same selected scene, regardless of elapsed time. Independent
faces of other identities in the same cue veto the attachment; same-cue
embedding conflicts are also checked. At least
`view_attach_min_support` separate cues must agree on the **same
identity and exact prototype**. A successful attachment never becomes
another prototype in this rebuild, and cannot become historical merge support.
No extra face inference, schema change, or rescan is required to retune it.

This can recover anchor observations that were withheld because a diverse
identity's full reference collection failed the global minimum similarity.
It **does not automatically fuse already accepted people** on the basis of
temporal proximity or one favourable prototype. Fragment pairs with mean
similarity near 0.45 and no independent cross-identity evidence (such as
the supplied scene 2 diagnosis) remain subject to the existing strict
merger rules. Lowering global cosine thresholds to force a merge is unsafe.
Temporal proximity is neither required nor evidence of identity. Independent
(scan, seconds) cues still prevent repeated detections at one timestamp from
artificially satisfying support requirements.

Omitting `anchor_view_matching` preserves the previous behaviour; the
bundled YAML opts in.

### Confirmed multi-view identity prototypes

Opt in with `matching.face.views.prototypes_enabled: true` and a configured
`matching.face.anchors.quality.max_pose_deviation`. This adds **several independently
confirmed appearance subclusters per identity**, not several identities.

After strict anchor replay and the existing auxiliary pass, the matcher derives
bounded per-view medoids from auxiliary faces **already matched to an anchor
identity**. Each view requires `view_min_support` distinct scan/timestamp
observations and pairwise exemplar agreement at
`view_cohesion_threshold`. A rough signed yaw signal from retained YuNet
landmarks divides left/right/other orientations before similarity grouping;
it is not a head-angle estimate, and embedding similarity still determines
the appearance subcluster. Up to `max_view_prototypes_per_person` strongest
views are kept, within `max_reference_mb`.

In a second frozen pass, previously unmatched auxiliary faces may match these
confirmed views. Match strength must reach at least the higher of `view_match_threshold` and
`matching.face.match_threshold`; increasing the global match threshold can
never inadvertently weaken view matching. Best and
runner-up scores are aggregated **per identity**, not per view, and must have
at least `view_ambiguity_margin` separation. Same-cue co-presence remains
strict; view-only attachments need `view_attach_min_support` independent
cues. New view-only attachments are **never used to bootstrap additional
prototypes within that replay**. The view prototypes never create people,
enter strict anchor reference snapshots, or contribute to identity mergers.

The view prototypes are derived deterministically during selected replay from
retained embeddings and candidate proof; no extra persistent schema,
model execution, or rescanning is required when adjusting matching settings.
The bundled YAML opts in, but configurations omitting the setting retain the
previous behavior. This deliberately cannot recover a completely side-profile
person without some initial anchor-confirmed observations. Tune the thresholds
on labelled examples before broad publishing: multi-view max similarity
increases false-positive exposure and is not a calibrated probability.

### Reference budget

`matching.face.samples.references.max_reference_mb` caps the sum of the float32 embedding array
bytes used as references in a lookup, including provisional new groups while
matching the selected scene. Compatible retained people from the same Stash
instance and model namespace participate even when their scenes are not selected.
Each person contributes at most `max_samples_per_person` vectors (default 32).
The default limit is 128 MB; the supported range is 1..65536 MB.
Fractional limits are accepted; 1 MB = 1048576 bytes (MiB). Exceeding it fails that scene's matching
instead of silently dropping people or samples. The error includes required bytes, configured limit
and the numbers of people/groups and samples reached at the failure.

SFace uses 128 float32 components (512 bytes per vector), while AuraFace uses
512 (2048 bytes per vector). For example, with 32 samples for every person:

| Compatible people | SFace reference bytes | AuraFace reference bytes |
| --- | --- | --- |
| 1000 | 15.625 MiB | 62.5 MiB |
| 5000 | 78.125 MiB | 312.5 MiB |
| 10000 | 156.25 MiB | 625 MiB |

People with fewer retained samples use less. Raising the byte limit only permits
a larger reference set; it does not reserve memory, increase samples per person,
improve the similarity scores or speed up matching. More actual references mean
more comparisons. This budget excludes Python/SQLite overhead, image buffers,
model memory and GPU VRAM, so leave room for them in system RAM.

For a larger library on a high-RAM host, an 8 GiB reference budget can be set with:

```yaml
version: 2
matching:
  face:
    samples:
      references:
        max_reference_mb: 8192  # 8 GiB; allocated only as references are loaded.
```

Existing YAML values remain unchanged after upgrading. Increasing this limit
does not require rescanning and does not change recognition thresholds.

During `recognition run`, the matching status shows reference MiB used/limit,
percentage, run peak, people/groups, sample count and stage. Snapshots are
throttled to once a second, with immediate stage-boundary and budget-failure
updates. A per-scene line and the final summary also expose usage, including
when `--progress-style off` disables the live status. For example:

```text
Face references scene 6306: 78.12/128.00 MiB (61.0%) peak=79.00 MiB (61.7%) people=5000 samples=160000 stage=retained
```

The peak is the highest logical reference demand across matching scenes in this
run, including provisional groups that may later be withheld and the first
over-budget request if one fails. It is not process RSS or simultaneous Python
heap allocation. `loading` is a partial reference load, `matching` includes
provisional groups, `merging` checks supported consolidations using the retained
references, `retained` is the bounded persisted set after successful
matching, and `cached` means the matching decisions were reused after reference
validation. `no_observations` uses zero references because matching was skipped;
it does not mean the database contains no people. Peaks are maxima, never sums
across scenes. The last snapshot and run peak are retained in the same SQLite's
`progress` (`references` phase) and `runs.summary.references`; these metrics need
no extra files. History writes occur after the matching transaction
so reporting cannot commit partially formed candidates.

Keep 128 MiB while the reported peak has comfortable headroom. If it approaches
the limit or a scene fails for this budget, and system RAM is available, increase
it to 268435456 (256 MiB) or 536870912 (512 MiB). The independent
`max_people_per_lookup` limit still applies. Changing this setting currently
changes the grouping policy fingerprint, so the next run recomputes matching
from retained vectors without repeating neural inference for unchanged scans.

Developer-only `evaluate_pairs` accepts explicit local same/different-person
ground truth and reports false matches/misses for that supplied dataset. Synthetic
vector fixtures prove grouping rules, not real-world face-recognition accuracy.
The default policy is labeled uncalibrated for a user's domain in stored provenance.

### Strict reference authority

Membership and reference authority are separate. Strict matching and independently
confirmed cross-scene anchors may supply references; same-scene bonus and view-only
attachments may not. The latest retained candidate decision controls authority,
including after retuning. Membership-only legacy anchors retain their former role.
Identity reports record `reference_role` for rebuilt assignments. Additional people
in a cue do not themselves veto recovery: destination occupancy and competing
embeddings still protect against confusing two people or reflections. Auxiliary
view matching chooses a pose-compatible prototype before ranking each identity.

### Representative strict anchors

The bounded reference bank selects quality and appearance/scene coverage from
all strict members, using at most twice `max_samples_per_person` in selection
scratch. Later scenes can replace redundant early cues. Duplicate scene/time
measurements do not fill the bank. Canonical output ordering and the same selector
are used for SQL loading, RAM snapshots and historical label comparisons.
`reference_selected` in identity reports describes the bank after that rebuild;
it is distinct from eligibility (`reference_role`).

Pose quality now measures yaw/pitch in the eye coordinate frame. Roll remains a
reported measurement but does not by itself disqualify an anchor after alignment.
The scanning quality contract is versioned: older scans remain retained history,
and a new invocation measures the updated contract rather than reusing stale
pose admissions. This may require a new scan on the first run after upgrading.

### Global confirmed anchor views

With `matching.face.views.anchor_view_matching`, a final frozen catalogue shares strict
appearance cohorts across selected scenes. `view_min_support`,
`view_cohesion_threshold`, `view_match_threshold`, `view_ambiguity_margin`,
`view_attach_min_support` and `max_view_prototypes_per_person` control these
cohorts too. Contextual and recovered members cannot train this catalogue.
Independent attachment support can come from different scenes; singletons and
competing identities remain withheld. Reports include the medoid, support IDs,
score and thresholds in `global_view` and mark these members as attachments.

Established fragments can consolidate through independently supported strict
cohorts even when other appearances fail whole-bank cohesion. The frozen graph
forms components from independently supported strong cohort pairs. Every pair
in a component must have strong evidence before any member moves. Weak external
neighbours remain competition evidence: they block a proposed component only
when their score falls within its internal evidence ambiguity margin. Co-present faces require
the stronger reflection threshold. No graph is recomputed from merged output.
`global_view_merge` records complete-component size, context and pair witnesses.
This consolidation is reversible replay, not a destructive Stash performer merge.

View exemplars use a bounded quality/diversity pool rather than the first eight
confirmations. Every independent confirmed cue contributes to medoid selection;
later evidence can replace redundant early samples. Pose hints admit neighbouring
neutral/side categories only within 0.02 of the 0.12 signed-eye-distance boundary.
Embedding, support, ambiguity and co-presence requirements remain in force.

### Selected runs and frozen global identities

A selected-scene rebuild still computes its strict partition from selected
evidence. Before label binding it reads a frozen reference bank from unselected
scenes, using only current members with strict authority, compatible model/scope
and quality admission, and latest complete scan evidence. No unselected images are
loaded and no unselected observations, candidates or scene links are rewritten.
Historical labels from selected scenes remain eligible for label-only reuse
across a rescan, preserving owned performer names and portraits.

Several independently accepted local fragments may adopt the same global label
when every retained representative matches frozen references unambiguously.
Co-present fragments cannot both claim that label. Withheld selected anchors can
also reuse an established strict identity; view-only matches require independent
attachment support and never become strict training references. Reports include
`historical_reference`, the matching path, source medoids and dependency hash.

The selected result cache includes the unselected strict reference context, so
reference repairs or superseding scans invalidate stale label proposals. Strict
replay checkpoints remain selected-only; the external binding stage is recomputed
after restore. Stash publication continues to update only selected scene links
and reuses verified owned performers, preserving manual names and associations.

### Simultaneous claims and deferred global identities

All matching passes resolve simultaneous pending claims before counting support.
Distinct detections claiming one person in the same cue must satisfy the stronger
reflection similarity threshold; exact duplicate detections remain one sample.
Conflict details are retained as `decision_conflict` in the identity report.

A coherent new local group is not sufficient evidence for a new global person
when compatible historical references provide ambiguous competing identities.
Such groups remain withheld with `historical_ambiguous_identity` and a
`global_identity_decision` describing the rivals and dependency context. Existing
selected ownership remains eligible for stable label reuse. These decisions are
reversible and do not rewrite unselected scene memberships or Stash profiles.

### Shared frozen references

A final strict retry rechecks earlier withheld anchors against the completed
selected strict catalogue. Its assignments are attachments, not new training
samples. Auxiliary queries can also use compatible frozen external cores and
views; reference owners are resolved to final global labels before attachment,
including when the selection has no anchors of its own.

With view prototypes enabled, auxiliary observations independently matched to a
core established before their source cue can corroborate a frozen appearance
view. A new, unowned local anchor hypothesis may attach to that earlier view
before receiving a global identity. Existing ownership, distinct-cue support,
competing anchors and co-presence remain checked. Such attachments cannot train
strict references, promote further views or form transitive merge chains. This
separates the geometry admission role from permission to train references.

### Production evidence and whole-flow evaluation

The fragmentation report uses the production strict reference admission and
quality/diversity selector, including compatible historical scans and current
reference authority. `reference_context` fingerprints that bank. Memberships
without strict references remain visible as `no_strict_references`; attachment
samples cannot distort strict similarity or local-core counts. Deferred global
rivals and simultaneous claim conflicts are included in withheld examples.
`confirmed_view_evidence` uses the same cohort checks as global consolidation;
pair evidence alone still does not establish complete-component merge safety.
Cross-scene comparisons include `production_match` from the frozen matcher.

For labelled local evaluation, `stash_ai.recognition.evaluation.evaluate_identities`
accepts records with `observation`, `scene`, explicit `truth` and `predicted`
(identity ID or `None`). It reports global and within-scene fragmentation, extra
fragments, mixed-identity merges, false split/merge observation pairs, coverage,
and pair precision/recall. Withheld samples lower coverage/recall and never form
one artificial identity. These metrics describe only the supplied ground truth.

`compare_identity_runs(records, predictions)` compares named observation-to-ID
maps from joint, separate, reordered or retuned runs. Comparisons use partitions
on common observations, so UUID renaming alone is equivalent. Missing keys mean
unprocessed observations; explicit `None` means withheld. Coverage changes and
partition changes are reported separately. Synthetic regression vectors verify
policy logic and do not establish accuracy on real video media.

### Global view resolution before label binding

Scene-local strict confirmations are frozen before auxiliary views propose
repairs of selected anchor hypotheses. Only an established core in the source
scene can train such a view; numeric scene IDs do not define a cross-scene
chronology. Old automatic ownership does not veto the repair. Historical label
votes are applied afterwards, preserving owned performer records. Co-presence,
independent support, competing strict anchors and frozen no-chain checks still
apply. Recovered observations remain attachments and cannot train another view.


### Durable verified auxiliary views and quality retuning

Selected runs also read auxiliary confirmations from unselected scenes. Each
source must still be an accepted direct `auxiliary_identity` membership and
must match its owner unambiguously against current frozen strict references.
Only independently supported coherent cohorts become `verified_view` references.
Historical/view/context attachments cannot train them. Source membership,
latest-scan supersession, current quality and rival identity checks are repeated
on every capture; the external cache dependency includes the durable auxiliary
evidence. Historical assignment proofs include `view_evidence` with authority,
medoid and support pointers. Cross-scene report matching reads this bank too.

A scanning policy hash controls detection-cache reuse, not embedding compatibility.
An unselected observation from a different detection policy may remain a reference
when its model namespace is unchanged and its retained current pose/alignment
contracts, detector score and measured quality satisfy the current gates. Missing
visibility measurements or old geometry/pose contracts exclude that fallback.
Rejected observations are never resurrected. No extra inference or schema
migration is required; raw observations and decisions remain the source of truth.


### Supported cohorts and unresolved outliers

A partial match can dissolve a local group only when more than half of its
independent evidence passes the final checks. Both selected and historical
comparisons count independent times and crops after simultaneous conflicts,
identity competition and per-view support checks. At 2 of 343, the group stays
assigned. At 8 of 9, eight supported attachments can move and one isolated
outlier can become `cohort_unresolved`.

A coherent remainder can keep its identity even when a majority moves. It needs
at least two independent strict anchors and must meet the configured minimum
identity support. Its members must match its own bounded strict references.
A split requires independently supported transfers that beat the strongest
remaining source reference by the applicable ambiguity margin. A majority can
still recover a single identity when the evidence cannot establish two distinct cores. Retained members keep their original roles
and transfers are attachments. The recorded `cohort_resolution` includes the
proposed and finally accepted independent support, total support, and whether
the source was retained.

Selected-fragment repairs use the global-view neighbour shortlist and also
consider small groups without a confirmed view. They require an unmatched
remainder and exclude targets that are themselves being repaired. All proposals
use frozen references from before the transfers.

View training now accepts adjacent pose categories near the same uncertainty
boundary used by matching. Every observed direction must remain compatible;
neutral evidence cannot bridge opposite left/right directions. Independent
support is pooled before promotion instead of being split across a hard bucket
boundary. Embedding cohesion and promotion thresholds remain unchanged.


### Consolidation competition diagnostics

Global consolidation now uses one frozen plan for runtime and read-only reports.
A strong neighbour chain with incompatible endpoints remains blocked; adding an
uncompetitive weak outsider no longer makes a complete strong component fail.
A near-threshold outsider or a high-scoring view with insufficient merge support
can still veto the component through the ambiguity margin. Competition is checked
against every member's weakest supported internal pair, including its other
appearance views. No merged output is used to recompute the graph.

`global_view_consolidation` records `incomplete_strong_component`,
`competing_view` or `no_supported_pair`, component size/context, supported degree
and the nearest external rival's score and gap. Isolated people with no candidate
neighbours do not receive redundant decision payloads. `global_view_merge` format
3 carries the same plan evidence. Scene fragmentation pairs expose this read-only
assessment as `global_view_component`; `can_merge` remains unset because a report
is not a selected replay or authorization to merge Stash performers.

### Independent scene cores

With `anchor_view_matching` enabled, a cold replay first establishes each scene's
strict cores independently. Previously replayed scenes cannot capture part of a
later scene's local core. One frozen complete-component pass reconciles compatible
strict cores using the ordinary strict thresholds, original cross-sample evidence,
outsider competition and the stronger co-presence threshold. Appearance-only
consolidation keeps its existing stronger view thresholds and support minimum.

Auxiliary observations before the first supported source core can use the complete
source scene. An already established source core retains precedence over later
provisional fragments, preventing a later anchor hypothesis from stealing the
auxiliary evidence that resolves it. A small accepted core without its own promoted
view may also attach as a whole to the independently frozen view bank. These
`selected_view_identity` attachments never train another view. Stable labels are
bound only after this partition is resolved; scan inputs and model inference are
unchanged. Matching policy v20 invalidates earlier derived decisions/checkpoints.

### Durable strict confirmations and reserve appearances

Direct auxiliary decisions record `strict_confirmation`: the frozen strict
witness observation IDs, owner and effective thresholds. Historical promotion
revalidates those exact witnesses under current quality, membership, latest-scan
and rival checks. Adding a different correct appearance of the same owner cannot
invalidate the original proof through a diluted global mean. Removed or reassigned
witnesses revoke the proof. Older decisions without this field are independently
revalidated against current strict appearance cohorts; recovered attachments never
become witnesses.

Production matching and fragmentation reports retain reserve confirmed cohorts.
`max_view_prototypes_per_person` controls the priority set: frequent and diverse
appearances are examined first, with the remaining confirmed appearances available
to matching and competition. It is not a semantic cutoff that can create a new
identity merely because its matching appearance ranked fifth. The former first-32
discovery cutoff is also removed in this complete mode. Candidate and retained
evidence are checked against `max_reference_mb`; exceeding the budget fails
explicitly instead of silently dropping a rare view. Matching policy v21 records
these changes; the scan and model caches remain reusable.

### Global reference registry and incomplete rescans

Historical strict cores and current independent scene cores now share a frozen
complete-component reconciliation plan. Ordinary strict compatibility and supported
strict appearance witnesses may nominate a pair, but every pair in a resulting
component must have its own valid proof. A mixed chain cannot consolidate by
reusing an intermediate union. Historical and selected co-presence are checked
together. Existing view-only query matches remain attachments instead of acquiring
strict authority through a provisional local identity.

The oldest historical label wins a supported component. Original physical sample
ownership, raw observations/crops and performer records are retained. Canonical
memberships and derived decision provenance may be repaired outside the selected
scenes in the final SQLite transaction; publication and stale-link reconciliation
in Stash still touch only the selected scenes. When an earlier historical core is
recognized by a newly available frozen source view, it becomes
`global_reference_attachment`, so its recovered appearance cannot train the next
recovery. Reports expose read-only `reference_registry` proposals and identity
exports retain the committed evidence.

A newer partial scan, or completed replacement without resolved membership,
temporarily hides old references. Those old observations can defer a possible
duplicate as `reference_bank_unavailable`; they cannot positively assign a person.
Unrelated new identities remain eligible. Latest scan state and gap evidence are
cache dependencies, so completing/restoring the source lets the next selected
replay resolve the deferred observations. Matching policy v22 records this flow.

### Unresolved support across runs

With `matching.face.cross_scene.provisional: true`, the latest unresolved anchor
observations are a durable support pool. A later selected cohort revalidates their
current quality/model compatibility and complete-scan status. Superseded, rejected,
other-namespace and auxiliary observations cannot establish a person. Independent
support counts `(scan, seconds)`, so repeated detections at one cue do not supply
additional votes. Candidate exemplars use the bounded quality/diversity selector;
new identities require a coherent frozen union rather than a weak bridge chain.

Views frozen from independent current strict cores or source-confirmed auxiliary
evidence can also recover older pending queries. Reference training cues never
count as query votes. Exact-medoid query support, global rivals, known membership
and simultaneous cross-view claims are checked before acceptance. New pool results
never train another view in the same pass. A final auxiliary reassignment that
revokes the frozen source owner invalidates its pool claims before commit.

Confirmed derived assignments, including still-unresolved older witnesses, commit
atomically with the selected replay and preserve original physical ownership.
Strict births use `cross_scene_provisional`; recovery through a view uses
`pooled_view_identity` and remains attachment-only. Late direct matches to an already
confirmed strict core also remain attachments. Raw scans/images are not changed or
reinferred. Stash links and portraits are still published only for selected scenes;
select an older backfilled scene to publish its existing identity association.

Pool input changes participate in external cache dependencies, and the committed
fingerprint includes successful backfills. Reports/exported decisions include
`provisional_pool` support, thresholds, witnesses, authority and deferral evidence.
The feature remains disabled when `cross_scene_provisional` is false. Matching
policy v23 invalidates older derived decisions without changing scan/model keys.

Recovered membership-only or damaged legacy decisions receive explicit attachment
authority, so the legacy strict fallback cannot silently promote their evidence.
Strict-core summary vectors remain immutable for reuse by the packed score cache.

### Supported pairs inside incomplete identity components

A connected but incomplete component may contain an unambiguous supported pair.
The frozen planner now proposes reciprocal unique best pairs and checks their
internal score against **every** outside identity, including the rest of the
original component. Equal alternatives and insufficient margins remain blocked.
Pair proposals are disjoint; merged output never extends another proposal.
Reports expose `partition_strategy`, `parent_component` and the closest rival.

Production applies these repairs only after all assignment/enrichment phases.
It freezes strict and confirmed-view proposals together and rejects incompatible
overlapping proposals. This prevents an early pair merge from training a later
recovery in the same replay. The first implementation finalizes selected strict
cores only; identities tied to unselected historical owners or carrying non-strict
members require their existing reconciliation paths. Current matching policy is
versioned so old rebuild decisions are recomputed from retained embeddings.

### Recovering uncertain pose from VTT geometry

A final query-only pass may match a neutral/side landmark category mismatch to
a frozen strict or independently verified view. Opposite side categories and
invalid geometry do not receive this exception. It preserves embedding, raw
rival, ownership, visibility and simultaneous-face checks and requires at least
two distinct query timestamps (or the configured higher attachment support).
Recovered observations record `pose_recovery` evidence and
`pose_uncertain_identity`; they remain attachments and cannot seed another look.
The pass uses only retained VTT observations and invalidates matching caches,
without invalidating scans or running inference.

### Matching independently supported strict appearances

`matching.face.views.strict_appearance_matching` is enabled in the shipped YAML and
requires `anchor_view_matching`. Omitted settings retain the previous behaviour
so an existing configuration can opt in and compare both variants with
`recognition evaluate`.

A coherent strict appearance with at least `max(view_min_support,
min_merge_support)` distinct timestamps can explain queries using the ordinary
`match_threshold` and `cohesion_threshold`. Every retained appearance witness
participates in mean/minimum scoring; a single best image cannot authorize a
match. Raw competing anchors, ambiguity, pose, visibility and co-presence still
apply. Complete selected fragments can attach to such an appearance only after
every member passes; reciprocal proposals and chains stay unresolved. Remaining
withheld queries need at least two independent timestamps. Both routes remain
attachment-only and expose `strict_appearance` evidence (inside
`shared_reference` for a whole-fragment repair).

With this option, provisional local groups also refresh bounded representatives
using quality and appearance diversity. Their original seed stays pinned, so
replacement cannot walk away from its origin. Later accepted cues can replace
duplicate early samples within `max_samples_per_person`; duplicate timestamps
cannot fill that bank. Once the bank is full, refreshes batch at most eight accepted timestamps and
flush at the end of the scene. The sampler reads at most the cap plus eight
observations, avoiding a full selection after every subsequent face.
No VTT rescan or model inference is needed.


### Promotion from one independently supported strict look

The single-root alternative to two disjoint parent looks records
`one_strict_view_in_two_source_scenes_and_two_disjoint_query_scenes` in the
promotion proof. Its one parent must have strict authority; a verified auxiliary
or previously promoted view cannot use this alternative. Each of two source
scenes supplies `max(view_min_support, min_merge_support)` independent timestamps.
The new appearance needs its own support across two additional scenes, disjoint
from every scene contributing to the strict source cohort.

Source-scene observation IDs remain part of `source_ids` even when bounded
representative selection chooses identical embeddings from an earlier scene.
Deleting/reassigning those observations, collapsing their timestamps or
superseding a source scan revokes the next promotion. A full replay rebuilds this
evidence from current VTT observations. Output remains generation one,
attachment-only, and cannot supply another promotion root. The existing two-parent
route remains available; a single-root negative birth hint also requires two
query scenes. No schema change, additional input sampling or inference is needed.

### Frozen match completion

Recognition now evaluates the best admissible appearance cohort instead of the
first matching cohort. Local scene priorities receive one frozen reassessment;
this does not promote any observation into a reference. Joint strict-appearance
and neutral/side pose recovery requires independent queries and preserves all
raw-anchor, ownership, opposite-side and co-presence vetoes.

Incomplete identity components can recover complete subgroups larger than two.
Every pair needs original frozen evidence, every outsider remains a competitor,
and overlapping incompatible proposals veto each other. Subgroup search is
bounded to 128 nodes and a quarter of `max_reference_mb`; on exhaustion the
previous conservative pair/component route remains. Provisional cross-scene
confirmation uses the same bounded proposal logic.

After a final subgroup repair, one retry uses the pre-merge witnesses with
canonical labels. It does not construct a new merged centroid, relax thresholds,
or use recovered queries as training evidence. Recovered memberships remain
attachment-only and require at least two independent timestamps. Matching policy
version changes invalidate previous derived decisions; VTT scans remain reusable.

### Face-rooted body perspectives

Face prototypes distinguish a measured neutral pose from unknown landmarks.
The bounded primary set gives a supported new direction precedence when it
covers additional witnesses. Reserve cohorts remain available in complete replay.

Body collection saves a small RGB scene signature and a conservative anatomical
torso direction per observation. Scene replay can recover a body appearance
using two disjoint short VTT tracks, each bracketed by strict face/body anchors
of the same owner. A cut, long gap, ambiguous competing body or contradictory
face ends the track. One shot contributes at most one witness. Recovered members
are auxiliary, and the proof retains the exact face roots and body witnesses.
A complete body fragment moves only when all its members agree on the same
target. This route works within a scene; global reconciliation uses the usual
original-witness safeguards across scenes.

### Retained VTT scene continuity

Local SapiensID paths compare adjacent cue evidence using shot appearance,
torso geometry and alternative owners. A change in VTT sampling cadence alone
does not cut a path or exclude a labelled holdout episode. An adjacent cue
can still contain a cut. Face roots on either side of a path can identify it
when the strongest admissible path is separated from its rivals.

The fragmentation report includes recorded face/body and body/body split
examples and pending global merges with their required scene selections.
Replaying that selection revalidates current evidence. The optional solver
comparison `--compare-scene-strategies` tests families on training goals
within `--max-trials`; provide a budget above 14 for independent finalist
tuning. The holdout reports back, contact and entrant coverage separately.


The shipped run and solver profiles enable local SapiensID tracks, independent face endpoints,
evidence-weighted scene membership, face deduplication and adaptive face views. Their RF-DETR/PMPose
pipeline also enables duplicate-pose suppression and SAM-pose2seg refinement with masked identity
crops. The updated body collection contract recollects selected cues on the first run. A one-ended
body path can query an independently face-rooted look as auxiliary evidence. Global joins require
current independent face endpoints, bounded face nominations and revalidation of co-presence and
original body witnesses. The merge proof records its source scans and a deterministic example.

### Automatic recovery of masked body fragments

The shipped settings enable this step in `recognition run`. The body plan uses
`matching.body.identities` with `tracklet_matching`, `body_first_matching`
and `defer_contact_births` enabled and `scene_bonus_mode: evidence`. The
additional search across short scans requires `matching.body.global.enabled`
and global `min_support` at most two. The fragment checks also require local
`min_support` and `contact_birth_support` at most two. No manual labels or
review decisions enter the match.

* In a shot where several people look alike, a complete frame of separate
  torsos can give each visible subject a local ID. A later sighting needs
  unambiguous movement or a reciprocal match that beats simultaneous rivals.
  With no suitable complete frame the run can withhold the entire group.
* In close contact, the system tests separate mask support for the head
  and torso. It checks alternatives including a swapped assignment. A
  returning partner can establish who else was present. A strict face
  assignment still needs independent face support. A questionable profile
  may attach to a supported appearance without contributing another vote.
* The extra search considers the last 32 scan records and explicitly selected
  scans when the selection has at most 32 entries. It filters for current,
  complete scans under the same policy and namespace. Each scan has at most
  32 cues and fits `contact_max_cues`. A pair used to reconstruct a fragment
  must fit that window together. The complete-frame pass considers up to
  12 subjects and the fragment pass up to 64 eligible body rows per scan.
  Ordinary global matching keeps its existing scope for larger scenes.
* Each proposal uses the same fixed input. Competing claims, conflicting
  faces, a reserved same-frame owner or a missing independent witness can
  prevent recovery. When a plan exceeds the available capacity the system
  discards that proposal batch. Only selected scans receive assignments.
  Attachments carry `reference_scope: scene` and stay auxiliary. A later
  automatic rebuild with both scenes selected can use evidence that was
  unavailable when the first scene ran alone.

In Inspect, compare the current reason with `previous_attempts`. For
example, `indistinguishable_bodies` means the match could confuse two
visible people. `mask_fragment_return` records a supported return and
`mask_face_consensus` records agreement between strict faces despite edge
contact. When comparing YAML settings, track assigned people and sightings
on both sides of each cut alongside false splits and false merges. An
unassigned sighting by itself cannot establish continuity.

When several people look alike, rejecting a body crop can hide one of
the simultaneous competitors. Repeated dense conflicts in other exposures
can still veto an appearance match if the recorded person count exceeds
the usable crops. A participant without a local rival blocks this fallback
unless the crop matches two distinct simultaneous subjects in a dense view.
Duplicate pixels and repeated timestamps cannot confirm a second conflict.

A full crop and a masked crop can carry a comparison penalty. That
penalty still applies to every match. When incomplete frames conceal a
repeated collision, the run also checks the unpenalized similarity of
simultaneous rivals. This check can only withhold a match. It requires a
penalized match in each dense view and no isolated subject under the
original cohesion rule. Inspect and the report retain the
`indistinguishable_bodies` reason with `raw_collision_veto` in the proof.

If a complete layout is unavailable in an already ambiguous scene, the
run can retain a partial layout. Both views must have independent crops,
the same shot and frame size, a verified transition within three seconds,
the same bounded count deficit and mutually consistent, separated torsos.
All retained torsos need original head and torso support inside their masks.
The configured minimum support and hidden-person limits still apply.
The widest qualifying pair wins. Only one exposure supplies scene-local
auxiliary IDs. Inspect and the report show `partial_visible_subject`, the
number of visible subjects, the detector count and the corroborating rows.
The other exposure remains unassigned. Neither view trains the gallery or
gives an identity to a missing person.

A local group can lose a competition before the run sees an independent
layout in another scene. If both recorded competitors were withheld,
no query has an owner or a usable face and repeated collisions are
documented in that view, the layout pass can reconsider the group.
It requires at least two simultaneous reciprocal matches. Each target
must have two independent source views and beat the other people across
all layouts. A repeated tile cannot supply a second witness. An unresolved
competition, a contradictory proposal or a masking-only veto prevents the
new path. Inspect records `deferred_competition` under `mask_continuation`
with the witnesses and margin. The result remains scene-local. A retained
import can nominate the old query for a joint rebuild. It must pass the
same checks again.

For incremental runs, `matching.consolidation.scope: selected` keeps previously
scanned scenes read-only. With `matching.consolidation.scope: retained` a
direct mask witness or a corroborated profile can nominate a previously
unresolved scan for one joint rebuild. The run checks the current scan head,
body contract, scene allowlist and `max_scenes` before expanding. It computes
the face and body assignments again in the rebuild transaction. Stored scores
and IDs cannot force a merge. Publication to Stash remains restricted to the
original selection.

When a retained scan is requested solely as evidence for a
`mask_boundary_path`, the run recomputes body assignments from the measured
scans with the ordinary face partition intact. This prevents a second face
replay from discarding independent face pairs resolved during the import.
An independent nomination for the same scan still requests the regular
joint rebuild. If other nominations exhaust the scene budget, the
supplementary crossing is skipped as a whole.

A one-cue clip can contribute an auxiliary endpoint (`mask_edge_support`).
The run checks the adjacent body and its alternatives, the original group
and a second face visible on both sides of the cut. It measures the face
against the stored mask pixels. Missing pixels, a face inside the query
mask or conflicting identities prevent this attachment. The other face
provides context and never supplies the target ID.

## Short foreground fragments and conflicting positions

The existing scene evidence mode, body-first tracking, deferred contact
births and global matching settings control these checks. No extra review
or tuning step is required. They operate on stored measurements, after
detection. A local or global decision policy change invalidates the
corresponding cached decisions.

* A provisional faceless singleton has to match every core witness at
  the stronger local match or cohesion floor. A good mean cannot compensate
  for a contradictory view.
* Two continuing occupied face positions veto a same-scene bonus. Rejected
  detections provide only positional evidence. A contradictory anonymous
  body core is withheld when both disjoint locations persist in adjacent
  views with unique counterparts. Each counterpart needs box IoU and
  appearance of at least 0.70 and a lead of at least 0.15 or twice the
  configured ambiguity margin, whichever is larger. The peer never gains
  a vote. Face assignments are independent.
* A crowded return needs a complete reciprocal layout or at least two
  simultaneous, distinctive correspondences. The supported subjects and
  their verified motion are the only sources. A return cannot seed another.
* A stationary return needs two to six full-torso views per side, one
  accepted side, independent pixels, compatible camera context, verified
  foreground IoU of at least 0.70 in **every** pair and appearance of at
  least 0.70 and at least the match floor plus two margins. These are
  conservative lower bounds for a stationary subject. Disjoint pixels,
  missing masks and competing owners veto this path. Dynamic returns use
  separate motion checks.
* Equal VTT origins permit checking both possible directions. Within-scan
  gaps, competing plans, face ownership, local support and camera checks
  still apply. An independent appearance clique with close frame context
  is counted once. Without close context require an extra interior query
  and a minimum similarity at least 0.12 or two margins above the floor.
  The bounded three-fragment turn requires four direct views, a separate
  recurring partner, an ordered timeline, a single-cue fragment and at
  most eight candidate fragments. These limits bound work, not the number
  of performers in a scene.
* The default selected scope leaves earlier unselected scans read-only.
  A joint rebuild can use both fragments. Under the existing retained
  scope, a newly confirmed linked face or one compatible complete layout
  may nominate an earlier scan for one ordinary joint rebuild. The scene
  allowlist, maximum scenes, contracts and reference budget still apply.
  Nomination never transfers an ID. A previously published owner cannot
  be reparented through these anonymous paths.

Inspect and assignment reports share the reasons
`occupied_face_positions`, `conflicting_body_positions` and
`mask_stationary_return`. Withheld means that the evidence remains stored
without an assignment. A provisional owner is not a confirmed match.
Local auxiliary recovery supplies no global votes.

A provisional singleton that fails the global floor can still be checked
as a scene-only auxiliary against two accepted views. This requires three
independent foreground masks with at least four head and three torso points,
no clipping or mask overlap, at least ten percent of frame area each, and
two successive intervals of at most ten seconds on one timeline. Every
comparison must clear cohesion and beat the visible alternatives by twice
the ambiguity margin. Two comparisons and the mean must clear the match
floor by a margin and the strongest edge by at least 0.10. This path never
creates a global alias. Inspect shows the proof as `mask_core_query`.

A query-only RF detection can raise box crowding on a previously visible
performer even when their foregrounds are disjoint. A pending two-view
pair can use `mask_group_confirmed` when the recovered box explains the
peak, the remaining boxes and ownership checks are clear, and both saved
masks and head locations pass the separation check. The second view must
be clean. The independent pair must beat the match floor by one margin
and every visible alternative by two. Inspect links the withheld peer
separately from the witnesses. Both views stay scene-local auxiliaries.
A later singleton can use this pair only with the same direct proof on
both views, the peer still withheld and all three comparisons above.
The singleton cannot extend this proof to another query.

For a two-view anonymous core, the occupied-position check also withholds
`ambiguous_background_motion` if both foregrounds cover under ten percent
of the frame, both frames are crowded and a jump leaves more than a full
body width between the boxes. It requires a separate masked rival that
leads by the ambiguity margin and exceeds the match floor by at least
0.10. This is negative evidence only. No identity is assigned to the rival.
In retained mode a unique accepted reference can also nominate a frozen
provisional stationary group or a complete provisional core query. The same
evidence must pass again inside the joint rebuild.

When both sides have only one independent body witness, no face
comparison, at least three detections each and boxes covering at most one
eighth of their respective frames, require the existing foreground
singleton margin of 0.15 above the local match threshold. These conditions
describe a small subject in a crowd, where a fragment cut can remove all
local rival context. They do not limit the number of people. Missing
dimensions never establish this condition. A failed comparison retains
the `weak_singleton_pair` blocker, leaving independent face evidence intact.

For a small crowded pair between 0.10 and 0.15 above the local threshold,
check the strongest measured alternative in each direction. Both reference
sets must be singletons. Each opposite cue must supply one to sixteen
other unrejected body embeddings in the same scan and contract. The pair
must lead every alternative by at least 0.15 and twice the configured
ambiguity margin. Missing comparisons retain the stricter floor. The
global pair report includes `crowd_rival_maximum` when measured. Peers
are veto evidence only and cannot cast a vote or change owner here.
Both verification paths charge the normal witness budget.

When the two accepted witnesses of a local mask query belong to one
earlier scan and the same owner, both scans may still contain provisional
body cores for another performer. In retained scope, nominate that scan
for one ordinary joint rebuild. The completed match identifies a dependency
only. It never gives the pending cores a shared identity. Selected scope,
scene restrictions, resource limits and the one-retry boundary still apply.

### Anonymous body label at face birth

In selected scope, a strict face group can receive the anonymous body label already
attached to its single recovered external view. The complete current group and
the frozen core must each provide independent masked witnesses with reciprocal
margins over every same-cue rival. Every usable face must have a confirmed
same-frame head and torso link. A rejected face casts no vote. Existing identities,
aliases, competing claims, incomplete scans and stale core policies are excluded.
The pass uses the existing global and local support, similarity, ambiguity,
short-scene and memory limits. It inspects at most 32 recent scans plus 32 selected
scans, 64 retained bodies per scan and 32 pooled view groups. If these checks
fail the ordinary face result stands. No historical body member is edited.
Inspect and exported decisions retain the body witness IDs, minimum score and
margin under `body_label_binding` on the new face group.

### Two independent contact masks in one scene

`mask_pair_evidence` can confirm an existing two-cue provisional owner.
The [small-profile check](../recognition-mask-gates.md#small-profiles-visible-in-two-thumbnails)
can also confirm a provisional singleton with a second masked body.
Both masks need a supported head and torso, compatible scale, no competing
claim, a reciprocal lead over all rivals and at least one separated view.
Body-only support requires adjacent observations within three seconds with no
unverified overlap. Two confirmed, consistent face links can support a change
of shot and tolerate small background boxes. Missing overlap metadata alone
never certifies a clean mask. The proof records both witnesses, similarity,
margin and whether faces contributed. The two observations remain auxiliary
and cannot serve as new global references. The previous provisional outcome
is retained. No changes are made to image generation or face membership.

When both unlinked bodies already qualified as independent foreground
queries, the pair records `mask_pair.prior_query`. A joint rebuild offers
these original queries to normal global matching before applying the
scene-only fallback. Only an unchanged pair can fall back. A successful
global confirmation retains its original reason and auxiliary role.

In retained mode, a direct provisional singleton and an intact pair can
nominate the other scan for one bounded replay in either arrival order.
The replay uses the ordinary thresholds, competing owners and vetoes.
Nomination alone cannot change membership. Linked faces, aliases, a
published owner, additional members or incomplete evidence prevent this
nomination. Selected scope leaves other scans untouched.

### Independent companion support across cuts

`mask_assignment_return` checks the same two simultaneous assignments as the
local solver against all six original witnesses. All four companion views
must agree pairwise, including against visible alternatives. A cut separating
the original support group requires a strong direct match of its two singleton
cores. One of the two opposite views must also carry a measured face link.
Only disjoint complete plans can be applied. Retained mode may nominate the
relevant scans for one ordinary replay after proving the whole pattern on
copies. Selected mode never writes a frozen fragment. Recovered observations
are auxiliary and do not vote for further global attachments.

### Continuous occlusion at a scan boundary

`mask_companion_return` uses the sparse companion check across an ordered
scan boundary. Two unclaimed head views must win against all competitors,
while a separate torso must independently match in all three pairwise
comparisons. The scans must be writable and the endpoint frame signatures
must agree within the existing camera tolerance. Repeated clock origins,
competing assignments and contradictory face ownership prevent recovery.
A torso with limited contact can corroborate a match without receiving
membership. The two labels are auxiliary and cannot seed the gallery.

`mask_occlusion_return` checks two distinct subjects in three consecutive
views. A new scan has no measured transition into its first cue. At that
boundary require an ordered short time interval, matching resolution and
nearby frame signatures on both paths. Within each scan a verified transition
is still mandatory. The same face, torso, independence and rival tests as in
the local occlusion check must hold. The third pair supplies verification only
and participates in conflict detection. A new companion label is allocated
only when the complete plan survives every veto in the transaction.

### Retained pixels around an unmasked neighbour

`mask_pixel_pair` checks the stored silhouettes before confirming a short
provisional pair. At least 70% intersection over union, one isolated supported
head in both masks, a measured link for the usable face, strong body similarity
and reciprocal margins are required. The rejected face supplies no identity
vote. Its rectangle only checks ownership of the crop. Missing bitmaps,
ambiguous foreground heads and insufficient memory disable this route.
Measurements precede scene worker dispatch. The masks themselves are never
added to worker plans. Inspect exposes the IoU, occupancy, body comparison,
margin and witness observations. This assignment is local and auxiliary.

### Repeated headless torso

`mask_torso_pixels` can confirm a provisional torso beside an otherwise
withheld observation. Require two complete four-point torsos, large high
confidence masks, observed zero mask intersection with peers, low unverified
box overlap, no linked face and no substantially covered face rectangle.
The foregrounds must share a majority of their union, have comparable size,
strong appearance agreement, reciprocal margins and verified continuity.
The proof reports the IoU and the largest measured face fraction. This does
not clear the neighbour's own mask warnings or establish global references.

### Retained pixel evidence at a cut

`mask_pixel_return` checks short, ordered adjacent views from different scans.
Every face rectangle is read at the original local cue before comparing
the stored masks. The torso-only check revalidates the camera transition
from the two retained frame signatures. A pair with one valid face link
must pass the stricter isolated head and silhouette test. No evidence is
attached on a shared clock origin, a missing bitmap or a frozen selection.
The retained planner may nominate the full input for one ordinary rebuild.

### Independent controls for a split contact group

`mask_controlled_return` uses the pair evidence rules at a short ordered cut.
Additionally require a third independent partial view that beats all its
rivals and a different returning subject with an accepted, consistent body
core at both ends. Only the two supported views receive local assignments.
The partial view stays withheld and all five observations participate in
the conflict check. A missing or ambiguous control leaves the pair unresolved.

### Anonymous label stability on a stationary return

Before a cold retained rebuild, snapshot prior body labels for small selections
(up to 32 scans and 64 assigned bodies per scan, within the reference budget).
Only after the stationary matcher accepts the complete pair, keep the older
anonymous label if the entire returning auxiliary group already held it.
The other group must consist entirely of unclaimed body anchors with no
different prior assignment. Both banks must be selected and writable, with
no tied faces, performer, alias or members outside the proof. Stale and
tentative assignments cannot authorize label reuse. The stronger bank keeps
its anchor roles. Its original local label remains in the physical origins
so a future rebuild still has to re-establish the match independently.
Inspect and exported decisions flag this outcome as `retained_body_label`.

### Retained owner with a contaminated auxiliary

An accepted group elsewhere can protect a local owner during a rebuild.
This must not override a measured `mask_unexplained_head` veto on an auxiliary
body attachment supported by two surviving local core anchors in different
cues. Withhold only that attachment, retaining the score and original witnesses
in its previous attempt. Leave the anchors, the unlinked face, and the other
scan untouched. Missing pixels and insufficient local support do not activate
this exception to owner protection.

### A new face pair with an existing anonymous profile

An accepted profile pair can already cite the exact two face observations that
subsequently establish a new identity across scans. In selected and retained
scope the newborn group can keep the earlier anonymous ID when the complete
frozen proof agrees on both body rows, the original face link is confirmed,
and the incoming observation has no admitted body. The replay must contain
exactly one selected member and one frozen claim. Both rows must still be
current, auxiliary, unclaimed by faces and exclusive to that owner. Ambiguity,
an existing face label, aliases, stale decisions, missing proof or insufficient
memory leave the ordinary face decision intact. This reuses the bounded
short-scan lookup for up to 32 birth proposals. No auxiliary becomes a reference.
Inspect and exported decisions show both sets of witnesses under
`body_label_binding` with basis `profile_face_witnesses`.

### Repeated upper-body views

`mask_repeated_upper_body` checks a provisional group after gallery matching.
It requires three to six independent cues with consecutive mask IoU at least
0.70, all-pairs IoU at least 0.60, and reciprocal appearance margins.
At least three face views must agree, including one verified shoulder link.
One disputed view may pass the body checks and veto the assignment, but its
face is excluded from positive evidence. At most 32 face boxes are read per
cue. An incomplete list, competing head, repeated pixel evidence or missing
bitmap prevents acceptance. The check can span up to three writable scans
with ordered clocks. Face memberships and gallery anchors do not change.

### Paired torsos without usable faces

`mask_body_pair` checks two independent provisional observations after
ordinary matching. Both need full torso support, reciprocally separated
appearance, compatible frame signatures and verified mask pixels. At least
one rejected face box must agree with the observed head keypoints and
mask. A second head, competing viable face or incomplete measurement vetoes
the pair. Lower overlap requires large high-confidence masks and two head
regions. Neither face is used for identification or promoted to the gallery.

Retained scope simulates selection on both the scan and its observations.
Two checks requesting the same set of scans count as one request. The
resulting replay checks all evidence and conflicts again. A previously
confirmed upper-body group can be nominated only with its full witness set.

For these two checks and `mask_companion_return`, an existing consolidation
request takes priority over an auxiliary update that could invalidate its
owner version. If only these mask checks nominate a retained scan, the run
rechecks the complete body proposals against the current face memberships.
It applies only uncontested proposals spanning the selection boundary.
This path leaves face clusters and gallery references intact. The original
selection alone gets a full rebuild cache stamp. Across scans these checks
require known, ordered, non-overlapping witness times. The same saved face
pixels or independence unit cannot supply a second positive vote.

### Concurrent face pairs and two-sample galleries

A peer can veto the second sample of a new local face identity even when
both faces have distinct counterparts in another cue. On this veto only,
the strict matcher checks two independent pairs within the same scan. Each
pair must be a reciprocal best match among all usable detections, clearing
0.70 and the ordinary threshold plus two ambiguity margins. Each lead must
be at least 0.15 and two ambiguity margins. Both cues need disjoint boxes,
eligible anchors and distinct saved pixels. No coordinate is compared
between cues. Missing hashes, multiple competitors or more than 32 viable
faces in either cue keep the veto. This bound limits the extra comparison
only. The ordinary candidate, support and simultaneous claim checks still
apply. Inspect and reports retain the two peer observation IDs, score,
threshold and minimum lead in `face_comparison`.

With strict appearance matching, an isolated strict query of a two-sample
gallery must also meet the existing compact-core floor (60% of the internal
similarity for two distinct samples). A close pair can otherwise attract a
third, unrelated singleton just above the absolute threshold. The check
covers provisional cross-scene matching, historical retries, unresolved
queries of known pairs and joint face claims. The losing alternatives stay
in competition. The matching policy changes, the embedding contract stays
the same.

### Competition within unresolved contact groups

A person may appear in a mask even when the observation is ineligible as a
gallery anchor. After local confirmation, a pending body-only group checks
each member against the other members and the separate people in their
respective cues. A member is withheld with `pending_body_competition` only
when every independent supporting view contains a stronger alternative.
The comparison uses the existing scene floor and foreground margin. Overlap
requires two distinct measured torsos in that cue. Repeated pixels, protected
owners, accepted identities and linked face anchors are excluded. There is
no cross-frame motion check.

Inspect and the assignment report retain the previous outcome, paired
observation IDs, original scores, alternative scores and the smallest lead.
The alternative cannot gain membership from this check. A withheld body
counts as unresolved even when its performer is represented elsewhere.
Matching format 75 rebuilds decisions with the new rule. Image features
and model contracts are unchanged.

### Anonymous competition with permissive body settings

Body-first evidence mode adds an exclusion check when both local match
and cohesion thresholds are below the existing weak-cosine band (0.13).
This protects a pair of distinguishable bodies from swapping while the
anonymous cores are still being built. Earlier strong evidence can otherwise
make a second simultaneous candidate invisible to the next roster pass.

Both pairings must be measurable from validated masks. The opposite pairing
must score at least 0.70 with a lead of at least 0.20 and twice the configured
margin. Both people also need unique independent support in a third cue.
These are the existing strong torso-pair appearance criteria. The additional
search uses the contact window as a comparison budget. Exceeding it keeps
ordinary matching for all observations. All competitors come from measured
views. No ordering or coordinate continuity across cues is assumed.

A late body-only roster proposal also yields to an occupied slot where
the existing attachment has at least two references and its minimum clears
the same score and lead checks against the proposal. This prevents a weaker
query from withdrawing both participants. Neither check assigns the
alternative directly. The original matching and copresence rules decide
the remaining claims. Matching format 76 refreshes decisions only.

### Repeated shoulders with incomplete face visibility

`mask_shoulder_support` admits only an entire provisional body group or its
fully checked extension. It uses three to six independent cues with both
shoulders, ordered clocks and a measured gap no longer than three seconds.
It rejects changes of view, missing mask pixels, competing heads, occupied
owners and other face regions reaching 15% occupancy in the mask.
One linked head must have consistent landmarks and shoulders but lack
confirmed mask continuity. The other heads must have failed visibility
measurement. They restrict the region only. No face is promoted or used
as an identity vote.

All body pairs must score at least 0.50 with a lead of at least 0.20 over
both sets of simultaneous rivals. One pair must reach 0.70. The mean must
reach 0.55 and exceed the stricter configured body floor by at least 0.20.
Tighter matching settings still apply. The actual masks must agree at least
0.70 IoU across every pair, with at least 80% of each linked head region
inside its own mask. Both shoulder pixels must lie inside in all but one
view and one shoulder pixel is required even in that view.
These checks apply only to the same short shot. They do not predict motion
or transfer position between recordings. Accepted bodies are auxiliary
scene evidence. Rebuilding with matching format 77 refreshes decisions
without changing embeddings or invalidating the underlying measurements.

### Scope of automatic recovery

A retained rebuild checks an otherwise fully accepted scan for a complete
scene-only repeated mask group when another scan still has a pending view.
This works in either selection order. The original owner and exact witness
set must pass the full checks again. A new accepted-only nomination is
limited to the repeated body group with frozen face membership. Selected
scope still cannot rewrite the retained side.

The reciprocal two-face exception to a co-presence veto is available only
with strict appearance matching, where the independent tight-gallery check
also protects subsequent matches. Other policies retain the original veto.
Matching format 78 refreshes assignments without changing inference data.

### Recovering two occupants after a rejected switch

A simultaneous alternative at each end still vetoes a proposed identity
switch. The veto by itself supplies no positive match. In a single scan,
`mask_distinct_occupants` can recover **both** alternatives as separate
scene-only auxiliary groups. This requires two independent cues within
the existing short-cut checks, the four exact witnesses to the veto,
two unclaimed counterparts held for missing anchor keypoints, and
reciprocal body comparisons ahead of every simultaneous rival.
Each silhouette needs measured shoulders inside its stored bitmap,
one separate rejected head region above and between those shoulders,
and no contact flags. The two masks of each person must overlap by at
least 0.70 IoU. The appearance floor is at least 0.70 and the lead at
least 0.15, with the stricter configured guards still in force.

A rejected detection can only constrain geometry. It never supplies a
face vote or enters the gallery. Both recoveries fail together when any
check is inconclusive, input pixels repeat, stored masks are missing or
the comparison cannot be measured within the workspace. Other members
of the vetoed core stay withheld. Inspect and the report retain the
previous veto and each new group's own witnesses, similarity, lead and
mask overlap. Existing representations remain compatible.

Recovery proposals are evaluated against the same snapshot. A stronger
or tied existing core blocks a duplicate identity. Overlapping proposals
cannot take turns claiming a shared witness or owner. Both must abstain.

If a cut separates the two cues, `mask_occupant_return` checks the same
four independent observations across two participating scans. It needs
one writable provisional singleton and one alternative previously held
for ambiguous background motion, with two unclaimed counterparts.
The two simultaneous boxes must be disjoint at both ends. The lead must
be at least 0.20 and twice the configured margin. Known, ordered scan
origins and the existing short interval and frame distance checks are
required. They cannot establish a match on their own. No unselected
scan can be rewritten. Inspect exposes both pairs, their overlap,
similarity, margin and witnesses. Matching format 80 and body policy 45
refresh the assignment decisions. The inference cache is compatible.

### Comparing simultaneous claims on the same core

With both body comparison floors in the weak cosine range, a scene
attachment and an ordinary auxiliary attachment can claim the same
person in one cue. The normal response is to withdraw both. A narrow
exception keeps the scene attachment when its measured mask and its
competitor are disjoint, neither has a usable face and both were already
accepted against the same anonymous core. The core attachment must
have a weak minimum. All of its witnesses must be available, independent
and undisputed anchors in other cues. At least two must also be witnesses
to the scene claim. A truncated bank or a third claimant blocks recovery.

Both bodies are compared to those same anchors again. The minimum
similarity of the scene claim must be at least 0.70 and beat the best
alternative by 0.20 or twice the configured margin, whichever is larger.
The competitor remains withheld for `body_copresence_conflict`. Inspect
and exported evidence include the common witnesses and the measured
limits. This never introduces a new owner or trains a gallery. The stock
body profile bypasses this check. Assignment format 81 and body policy 46
invalidate previous decisions, leaving the measured inputs compatible.

For provisional face support, repeated imports of a VTT tile with retained
pixel provenance contribute at most one vote. The sheet content digest and
tile rectangle identify the source even after a clock change, a new scene ID
or another crop. This applies both to a joint rebuild and to backfill from
the unresolved pool. A different rectangle on the same sheet still passes
through the timestamp and pixel independence checks. Legacy rows without
pixel evidence keep those checks. Historical replay keys include the source
manifest so that a changed tile cannot reuse an obsolete support decision.

For a disputed shoulder, the scene-local `mask_pair_evidence` check can use
the opposite shoulder, both hips and both ears if their measured mask paths
connect the visible side to the head region. The second exposure needs a
complete provisional anchor with a confirmed same-frame face link. Both
views require high-confidence separated masks. The two co-present bodies
also have to match independently. Competing owners, duplicate evidence,
other faces inside the silhouette or a failed face guard veto the match.
The direct body score must clear the configured match and cohesion floors.
The proof reports `visible_shoulder` and `counterpart_score`. Both decisions
are auxiliary and local. The rejected face remains rejected.

The same tile check also runs before the initial local face support decision.
It is scoped to the candidate person, so two people present in one VTT tile
can each use their own observation. A shifted timestamp with another crop
of the same tile cannot create a new two-view identity. The strict scene
cache key includes the input manifest.

The same source check applies to a reciprocal face pair used to resolve
a competing match. Two recrops of one VTT tile cannot resolve a veto,
even if both face rectangles and both crop digests changed.

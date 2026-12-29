# Facial recognition

Recognition is an explicit VTT-based workflow, independent of tagging. It creates
anonymous Stash performers and additive scene links from retained face/body evidence.
Optional video decoding is used only for portraits. It is never started by `--models all`.

[Compare labelled cues, inspect unassigned results and configure solver trials](recognition/review-tools.md)

## Recover two local tracks in a contact clip

Use `recognition contact-recover` for 2–12 different frames from a short
sequence with the same two principal subjects. Select original VTT indices or
repeat `--frame` for local RGB images. The command performs inference on
original pixels and writes a new private JSON file.

```powershell
python stash_ai.py recognition contact-recover --scene-id 123 --cue-index 12 --cue-index 15 --cue-index 16 --cue-index 17 --output clip.json
python stash_ai.py recognition contact-recover --frame a.jpg --frame b.jpg --frame c.jpg --device cpu --output local.json
```

The default runs RF-DETR-Seg Large upright and a quarter turn, plus 2XL
upright. Both model instances stay loaded for the clip. Use `--single-model`
for Large alone. Model paths, download policy, device and precision follow the
recognition YAML. The command uses an independent candidate threshold of 0.1.
It does not change run settings, the face database or published performers.

Each frame in `contact-tracks-v1` has original dimensions, an RGB fingerprint,
and a status. Only `candidate` has two track numbers, 0 and 1. Their meaning is
local to this output. A small margin indicates an uncertain orientation. Review
both subjects together before using any link. `duplicate`, `no_pair`,
`ambiguous` and `isolated` cannot establish a link. Region bounds are half-open
pixel coordinates. To decode a mask, base64-decode, zlib-decompress, then use
`numpy.unpackbits` with `count=width*height` and reshape to (height, width).
The output includes sensitive silhouettes. It contains no encoder vectors.

Prefer four or more distinct views from the same clip. The JSON `review`
flags indicate short or incomplete context, low orientation margin (under
0.05), single-model operation and conflicts with existing owners. These
are warnings. A margin is a relative score. For at least three usable frames,
a second assignment can favor more foreground and closer silhouettes if
both mean contact and mean box overlap increase substantially. The
`contact_retry` flag identifies that solution. It reuses the same model
outputs. For low-margin clips, `color_retry` identifies an alternate
orientation based on contrasting saturated colors on opposite subjects in
at least half the usable frames. Check the original images for team colors,
lighting changes and bystanders. The displayed margin is the original
appearance margin before color correction. Provide the frames in time order.
In complete clips of four or more views, `endpoint_retry` marks a boundary
pair recovered from its closest adjacent foreground. It requires a spatial
anchor and better agreement for the lost mask without sacrificing the other. Check for cuts at the endpoints.
When one proposal is over eight times larger than the other in multiple
frames, a retry looks for two masks covering the large silhouette instead.
It needs two supporting frames. Unresolved affected frames are ambiguous.
`size_imbalance` and `separate_foreground` flag potential bystanders.
Add `--review-html review.html` to `contact-recover` for an offline comparison.
The requested page embeds sensitive cue images. Open it in a browser
supporting DecompressionStream. Keep, swap or exclude a pair, or select an
alternate model proposal. Only review mode includes this larger mask pool
in the source JSON. If the detector missed a person, choose **Draw both
silhouettes** and trace the visible parts using the two track buttons.
Use 3 to 512 vertices per person. Outlines must overlap by less than 35%
of the smaller silhouette. The importer records manual masks with a null
confidence. Duplicates can only be excluded.
The exported decisions file records pixel fingerprints and reviewer choices
without changing the original results, the database or Stash.

Apply the file saved by the review page to that exact clip offline.

```powershell
python stash_ai.py recognition contact-review --tracks clip.json --decisions contact-decisions.json --output reviewed.json
```

The `contact-decisions-v2` export binds the entire original result, including
mask choice and order. Older v1 decisions lack that binding and must be
reviewed again. The new `contact-reviewed-v1` file has `reviewed` or
`excluded` frames. It discards stale database links. By default, this runs
without models or a database and never publishes to Stash.

For an optional read-only check after corrections, add both
`--link-retained --scene-id 123` to the **contact-review** command. This requires
a review of that VTT scene. It reopens the scene and checks cue order,
timestamps, image dimensions and RGB digests, including excluded cues.
It then compares only reviewed pairs with a compatible completed scan.
A box alone cannot verify a reviewed silhouette. A high box score without
a stored mask stays ambiguous (`missing_stored_mask`). A withheld linked
observation may expose an `anonymous_fragment` for diagnosis. It supplies
no accepted owner. No review operation changes stored memberships.

Append `--link-retained` to a VTT recovery command to cross-reference the
current completed run. The same read-only comparison can run automatically
after a successful normal run and model cleanup.

```powershell
python stash_ai.py recognition run --scene-id 123 --contact-cue 12 --contact-cue 15 --contact-cue 16 --contact-output result.json
```

All ordinary run publication settings still apply. The secondary pass writes
only its JSON. It requires the same Stash scope, complete source fingerprint,
recognizer, scan policy and body contract to link a retained observation.
A sampled or stale scan can still yield new local tracks without links.
Mask IoU of 0.50 or box IoU of 0.70 is required, with 0.10 separation in both
directions. A stored mask covering at least half the peer silhouette is ambiguous
(`contains_peer`). With no stored mask, the enclosing box is less precise
and the coverage veto applies at 75%. Rejected observations remain rejected. Inspect `retained.conflict`
for either a track spanning multiple accepted owners or one owner occurring on
both sides. If the optional pass fails, retry it via `contact-recover` alone.

With `paired_contact` and body tracklet matching enabled, the ordinary
scene rebuild can also retain an `anonymous_fragment` in the proof for
withheld bodies missing the regional pose layout. It requires at least
three consecutive independent cues in the same shot. Every pair must
clear the configured thresholds against all measured rivals in both input
views. Only the two largest crops per cue can start this path. Gaps,
missing rivals and competing tracks prevent a join. The label is available
to the fragmentation report and the unanimous track retry. It grants no
ownership, reference role or publication permission by itself.

For independent confirmation of ordinary pending VTT body groups, set
`body.collection.foreground_probe` to `paired_contact` before recollecting.
This mode compares two SapiensID inputs and measured rivals under the usual
anchor gates. To confirm a pending group early, the voters must occupy
consecutive original VTT cues within a single verified shot. A recorded
gap at the first voter, an unverified transition, a missing origin or
conflicting evidence about mask ownership leaves the group for ordinary
scene analysis. This also protects the edges of anonymous fragments.
The check uses source indices and the scan's gap flags, without a fixed
maximum in seconds. The clip command works independently of this setting.

The paired proof reports `contact_continuity` for a broken or unknown
sequence and `contact_occupancy` for a disputed silhouette. These are vetoes
of early confirmation only. Existing paired observations can be rebuilt
without a model pass. Changing the collection mode still requires recollection.

## Run recognition

Install the [CPU or GPU application profile](../constraints/README.md). Both
include the dependencies used by the shipped RF-DETR-XL and PMPose configuration:

```powershell
python stash_ai.py recognition run --scene-id 123
python stash_ai.py recognition run --scene-id 123 --scene-id 456
python stash_ai.py recognition run --scene-range 100-200 --scene-range 500-650
python stash_ai.py recognition run --scene-range 100-200 --scene-range 500-650 --scene-id 900
python stash_ai.py recognition run --all-scenes
```

`--scene-range START-END` selects existing scenes by numeric Stash ID, including
both endpoints. Repeat it for multiple ranges and combine it with `--scene-id`;
their union is processed once per scene, in ascending numeric ID order. Gaps in
the ID sequence are skipped, and a range with no existing scenes adds no work.
Both endpoints must be positive integers with START <= END (`123-123` is valid).
Ranges reuse the paginated scene-ID listing once per invocation (with its existing
100,000-scene listing limit), without fetching media for unselected scenes or
expanding every integer in a range. An explicitly supplied `--scene-id` still
follows the normal single-scene lookup, including error reporting if it is missing.
`--all-scenes` cannot be combined with either selection option. Ranges are
available for `recognition run` only.

Set `STASH_URL` and, when required, `STASH_API_KEY` as in the [quick start](../README.md#quick-start).
`--all-scenes` snapshots the scene IDs for one finite invocation. Missing pinned
assets download on first use when `execution.models.download_missing` is enabled.
Use `--face-config PATH` and `--faces-db PATH` to select configuration and state.
CUDA is the default; use `--device cpu` with a CPU installation. Only explicit
`auto` permits CPU fallback. See [model/runtime setup](recognition/models.md).

## Check threshold relationships

```shell
python stash_ai.py recognition check-config --face-config facial_recognition.yml
python stash_ai.py recognition check-config --face-config facial_recognition_solver.yml --all --json
python stash_ai.py recognition run --scene-id 123 --check-config
```

The standalone check reads the effective policy offline, including defaults and
inherited settings. Each finding shows the input YAML paths, their values, the
effect on a specific route and a tuning suggestion. `--all` includes passing
checks for active routes. The optional run flag prints findings to stderr before
processing scenes. Both forms leave the YAML untouched. Advisory findings return
success and normal configuration validation still rejects invalid YAML.

| Area | Relationships checked |
| --- | --- |
| Face admission and matching | Scan, query and anchor floors, auxiliary eligibility, mean versus weakest reference, ambiguity, same-scene bonus, provisional birth and co-presence |
| Face Views | Effective View match and margin, cohesion, reflection strength, local and historical promotion support, contextual evidence, pose recovery and reference capacity |
| Body and hybrid | Collection versus anchor admission, adjacent-cue and turn thresholds, local versus global similarity, scene bonus versus cohesion, provisional global support, hybrid face veto, body rival margin and fallback bank size |
| Pose and masks | PMPose output and prompt gates, duplicate core counts and agreement, recovery mask floor, positive prompt count and coverage, overlap-only refinement |
| Sampling and portraits | Per-scene cue caps versus independent support, anchor admission versus soft portrait targets, ranking weights and opposing mouth preferences |

For example, a body match threshold of `0.85` and a track threshold of `0.845`
leave a `0.005` interval for weaker adjacent-cue matches. A null track threshold
inherits local body cohesion. With a scene bonus of `0.06` and local cohesion
of `0.84`, the same-scene roster route still needs every witness to score at
least `0.84`, so the mean can drop at most `0.01` below `0.85`.

`warning` identifies a prerequisite or capacity that limits a specific route.
Shared quality floors, ranking targets and effective maxima are valid and visible
with `--all`. `--min-score-gap` sets the diagnostic spacing for adjacent-cue
body continuity (default 0.02). A zero gap setting still reports an equal or
reversed cutoff. JSON rows mark solver constraints with `solver_constraint`.
Rows with `preserve_input` compare reachability with the original YAML. A warning
already present in the input can be inspected while the solver continues.
Zero face ambiguity margin and a co-presence cutoff at or below the ordinary
face cutoff generate tuning advice.
Counts, pixels and sharpness use their own units. A static check describes
which scores could pass. Use [labelled replay](recognition/evaluation.md) to
measure changes in actual assignments.

## Choose a workflow

| Task | Guide |
| --- | --- |
| Inspect detector output or compare one cue across settings | [Detection audits](recognition/detection.md) |
| Select face recognizer, person detector or pose model | [Face models](recognition/models.md) · [Pose backends](recognition/pose-backends.md) |
| Configure body evidence and face/body merge rules | [SapiensID](sapiensid-hybrid.md) |
| Understand anchors, auxiliary samples and views | [Identity matching](recognition/identity-matching.md) · [Reliability rules](recognition/reliability.md) |
| Refresh portraits, change crop policy or apply names | [Portraits and names](recognition/portraits.md) |
| Export identity evidence or inspect fragmentation | [Reports and exports](recognition/reports.md) |
| Tune parameters against explicit performer sets | [Solver](recognition/solver.md) · [JSON report](recognition/solver-report.md) |
| Review manual groups and recognition decisions without images | [Fragmentation ZIP](recognition/reports.md#review-builder-groups-against-recognition-runs) |
| Run concurrent solver trials | [Parallel solver](recognition/solver-parallel.md) |
| Inspect, prune or compact the recognition database | [State and maintenance](recognition/storage.md) |
| Diagnose slow runs, memory or recovery | [Execution](recognition/performance.md) · [Portrait performance](recognition/portrait-performance.md) |
| Measure correctness and speed | [Evaluation](recognition/evaluation.md) · [Benchmarks](recognition/benchmarking.md) |

## Recognition YAML v2

The shipped [policy](../facial_recognition.yml) and [execution profile](../facial_recognition_execution.yml) together list every
setting with operator help immediately below it. The file groups settings by
stage: face scanning, pose detection, SapiensID collection, identity matching,
portraits, execution, storage and naming. Recognition runs use RF-DETR-XL for
person boxes, PMPose for COCO17 points, LVFace-B for face embeddings and SAM 3
for instance masks in the shipped profiles. Masks contribute to sharpness,
box expansion and overlap; masked body-encoder input, pose refinement,
keypoint filtering and body admission are disabled in these profiles. Both profiles
collect body evidence, create scene-local identities and merge supported identities
across scenes, including VTT cues without an accepted face. Set
`matching.body.global.enabled: false` to keep matching local to a scene.

Existing version 1 files still use their original settings and omitted-field
defaults. To convert a local file and retain its effective policy, run:

```shell
python stash_ai.py recognition migrate-config --face-config local.yml --output local-v2.yml
```

The output must be a new file. This offline command needs neither the recognition
database nor model weights. Keeping the files in the same directory preserves
relative paths. Exporting elsewhere rebases paths to their original locations.
Equivalent settings reuse the face scan, person evidence and body contracts.
Changing the actual model or a collection threshold still changes its contract.

| In a v1 file | In a v2 file |
| --- | --- |
| `models.detector`, `models.recognizer` | `face.detector.backend`, `face.recognizer.backend` |
| `sapiensid.pose.detector`, `sapiensid.pose.backend` | `pose.detector.backend`, `pose.estimator.backend` |
| `sapiensid.pose.batch_size` | `pose.detector.frame_batch_size` and `pose.estimator.vitpose_plus_large.batch_size` |
| `clustering.min_auxiliary_face_pixels`, `clustering.min_anchor_face_pixels` | `matching.face.samples.minimum.min_face_pixels`, `matching.face.anchors.quality.min_face_pixels` |
| `sapiensid.identities.anchor_keypoint_rules` | `matching.body.anchors.keypoint_rules` |
| `sapiensid.matching.face_floor` | `matching.hybrid.face_floor` |
| `execution.rebuild_memory_bytes` | `execution.rebuild.memory_mb` |

Memory limits use MB (1 MB = 1048576 bytes) in v2; divide legacy byte values
by 1048576 when renaming a key. Fractions are supported. Existing v2 byte keys
remain readable, and `migrate-config` converts them to MB. See
[units and migration](recognition/performance.md#memory-and-disk-units).

Detection sweeps and tuning grids accept either spelling. Solver winners and
YAML diffs use the layout of their input. A diff is applied to that input.
Under `pose.point_quality`, set the shared PMPose thresholds for SAM refinement
and duplicate detection. A stage may override any threshold; `null` inherits it.
The final pose-estimator filter and body-anchor rules are independent.

Recognition configuration examples in these guides use v2. Merge example fields
into the corresponding sections of your file; omitted fields retain your settings.
Existing diagnostic reports may still use internal v1 names, and solver output
follows its input layout. The separate performer-names file retains its own version 1 schema.

## State and publication

Ownership uses an exact installation/person token in performer details, never a
name-only match. Each mutation intent is committed to the face SQLite before
dispatch. Lost creation/link/unlink and legacy merge responses are reconciled by fresh Stash reads;
unresolved outcomes are withheld without blindly retrying. Existing manual links
are preserved with Stash's `ADD` mutation. Selected-scene runs do not resume links
for other scenes. Exit 0 means the finite selection completed; exit 1 records
partial/failed work, and interruption returns 130 from the root launcher.

`facial_recognition.yml` configures face and body evidence, matching and portraits. Numeric matching
thresholds are cosine similarities, not calibrated probabilities. The initial
0.65 match/0.60 cohesion defaults prioritize withholding uncertainty; they do not
claim measured accuracy on a user's VTT library. OpenCV's example LFW threshold
is not used as a Stash-thumbnail accuracy guarantee.

All relative model, database and names paths resolve against the selected YAML
directory. Missing default YAML uses bundled defaults; an explicitly selected
missing file fails. Values are immutable during an invocation. The default
`faces_state.sqlite3` is reserved for face information and is independent of
tagger state/history. A names/portrait/threshold setting is not a raw model identity.

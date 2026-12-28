# Person detectors and pose backends

Person-mask consumers can be configured independently through `pose.mask.apply_to`;
see [mask applications](mask-applications.md). Legacy `pose.refinement` settings remain accepted.

[Documentation index](../README.md) · [Recognition workflow](../facial-recognition.md)

- [First-pass pose crops](#first-pass-pose-crops)
- [CIGPose-L keypoints](#cigpose-l-keypoints)
- [ViTPose++ Large keypoints](#vitpose-large-keypoints)
- [PMPose keypoints, presence and visibility](#pmpose-keypoints-presence-and-visibility)
- [SAM-pose2seg masks, second PMPose pass and tight-box recovery](#sam-pose2seg-masks-second-pmpose-pass-and-tight-box-recovery)
- [Duplicate PMPose detections before SAM](#duplicate-pmpose-detections-before-sam)
- [Sapiens Pose keypoints](#sapiens-pose-keypoints)
- [D-FINE person detectors for Sapiens / ViTPose / PMPose](#d-fine-person-detectors-for-sapiens--vitpose--pmpose)
- [RF-DETR-XL person detector](#rf-detr-xl-person-detector)
- [Shared geometry and existing YOLO configurations](#shared-geometry-and-existing-yolo-configurations)

See [SapiensID setup](../sapiensid-hybrid.md) for installation and body matching.
Recipes below use **v2** configuration. Merge the shown fields into the
corresponding sections of your existing YAML; unshown fields keep that file's values.
For an older file, use [configuration migration](../facial-recognition.md#recognition-yaml-v2) first.

## First-pass pose crops

CIGPose-L, Sapiens, ViTPose++ and PMPose take the initial keypoints for each person from
pixels inside that person's detector box. The adapter clips the box to the
frame, centers its pixels on a fixed-size canvas and fills the remaining space.
The canvas size belongs to the **pose estimator**. It is 768×1024 for Sapiens,
288×384 for CIGPose-L and 192×256 for ViTPose++ and PMPose (width × height).

```yaml
pose:
  estimator:
    first_pass:
      resize: fit
      padding: white
      upscale: bilinear
      downscale: bilinear
```

| Setting | Effect on the first pass |
| --- | --- |
| `resize: fit` (default) | Scale the whole box up or down, preserving its aspect ratio, until one side fills the canvas. |
| `resize: native` | Copy pixels at 1:1 when the box fits. If either dimension exceeds the canvas, proportionally shrink the whole box until it fits. |
| `padding: white` (default) | Fill unused pixels with RGB (255, 255, 255). |
| `padding: model_mean` | Fill with the model's rounded RGB training mean, about (124, 116, 104). This gives values close to zero after normalization. |
| `upscale` | In `fit`, enlarge smaller boxes using `bilinear` (default), `bicubic`, `lanczos3` or `spline36`. Selecting `no_upscale` keeps smaller boxes at 1:1, as in `native`. |
| `downscale` | In both modes, reduce oversized boxes using `bilinear` (default), `bilinear_aa`, `area`, `bicubic`, `lanczos3` or `spline36`. |

At 1:1 the crop is copied pixel for pixel. When a filter runs, it samples the
detector box before padding is added. The SapiensID embedding stage has its own
`body.encoder` settings.

For example, a 281×109 box in Sapiens occupies 768×298 pixels in `fit`
mode, with 363 rows of padding above and below. In `native` mode it occupies
281×109, leaving about 96% of the canvas as padding. For ViTPose++ the same
box exceeds the 192-pixel input width, so both modes preserve the entire box
at 192×74. The first pass excludes
padding when selecting coordinate or heatmap peaks and maps valid landmarks back to the
original frame. Overlapping people can still contribute real pixels inside
the same box.

An enabled masked second pass or collision retry can sample the usual wider
scene crop, with the conditioning configured for that retry. To compare filters
or fills, edit `pose.estimator.first_pass` in Tune Detection, rerun the same cue
and inspect the initial keypoints before the output filters. Changing the
effective first-pass settings invalidates initial top-down pose and derived body
evidence. Re-run recognition on the affected scenes to regenerate it.
Single-stage YOLO and RTMO use their own
full-frame inference.

## CIGPose-L keypoints

Choose `cigpose_l` in Tune Detection or merge the following fields into
`facial_recognition.yml`. The backend uses the published **COCO17** model,
with a 288×384 RGB input, CSPNeXt-L backbone, one graph intervention per view
and SimCC coordinate decoding. It works with the existing person detectors,
RF mask-first, RF rotations, duplicate suppression and optional masked retries.

```yaml
pose:
  estimator:
    backend: cigpose_l
    cigpose_l:
      directory: ''
      batch_size: 4
```

`batch_size` counts people across frames, from 1 to 16. One forward evaluates
the original and mirrored views together, swaps the left/right labels and
averages the two coordinate vectors before peak selection. Each rotation
adds another crop. The PMPose flip and precision options have no effect here.
Pipeline profiling records `cigpose_batch_N` by crop count.

The default `execution.gpu.cigpose_precision` in `facial_recognition_execution.yml`
is `fp32`. Optional `fp16` and `bf16` require CUDA. Decode and flip averaging
use FP32. Recollect evidence when changing estimator or precision.

**Calibrate scores when switching models.** The confidence is the smaller
of the X and Y SimCC peaks, clipped to [0, 1]. A non-positive peak drops the
joint. CIGPose-L has no separate presence or visibility heads. Mask prompt
and deduplication code uses confidence as a proxy for both. Tune Detection
labels these proxies. PMPose output thresholds are inactive. Start by comparing
keypoints on the same cues and adjust `pose.estimator.keypoint_score_threshold`
and `pose.point_quality` for this model.

The first use downloads the [authors' weights](https://drive.google.com/file/d/14GUos6gnw3Rm78SPPIb48DnK5gzhzFAb/view)
into `execution.models.directory/cigpose_l/<source revision>`. The source
[configuration and model release](https://github.com/53mins/CIGPose/tree/7086d7907e93fe15dce3ede7967aabe5af8c88ec)
identify the COCO 384×288 checkpoint. For offline use or a Google Drive quota
error, put `cigpose-l_coco_384x288-best_389e.pth` in the folder specified by
`pose.estimator.cigpose_l.directory`. Relative paths resolve beside the YAML.
The loader checks 385,489,106 bytes and SHA256
`ba0cadc64b744d1cd584763b44352471fba55530846d23054abd7a8667069983`
before restricted `weights_only=True` loading and strict tensor validation.
The existing CPU/GPU environments supply all runtime dependencies.

Set `STASH_AI_CIGPOSE_SMOKE=1` and optionally `STASH_AI_CIGPOSE_DIRECTORY`
to run `python -m pytest -q tests/test_recognition_cigpose_smoke.py`.
The CPU test compares a fixed padded crop against the authors' inference
implementation and also exercises the tight first pass.

## ViTPose++ Large keypoints

For a separate top-down pose estimator, install the updated CPU/GPU profile
and select:

```yaml
version: 2
body:
  enabled: true
pose:
  estimator:
    backend: vitpose_plus_large
    vitpose_plus_large:
      directory: ''
      batch_size: 4
  detector:
    frame_batch_size: 4
```

The dependency file includes SciPy, required by the Transformers processor for
affine crops and heatmap decoding. If an existing installation reports
`NameError: name 'inv' is not defined`, reinstall the updated
CPU/GPU profile in the active environment and restart the
process. Missing SciPy is now reported before ViTPose assets are downloaded.

The shipped v2 configuration uses RF-DETR-XL boxes. To use YOLO boxes, select
`pose.detector.backend: yolo` and configure weights under `pose.detector.yolo`.
Detection thresholds and limits live under `pose.detector`. ViTPose++
Large replaces its keypoints for **every** accepted person, including people
without a detected face. The COCO expert (`dataset_index=0`) returns 17 points
in image coordinates. Shared boundary/confidence filtering, face association,
SapiensID's 22-point input and audit overlays remain in use. `audit-detection`
and `audit-alignment` select the same backend as recognition. Existing v1 files
retain their YOLO defaults until explicitly changed or migrated.

The first use downloads the three pinned files from
[`usyd-community/vitpose-plus-large`](https://huggingface.co/usyd-community/vitpose-plus-large/tree/e211df377e49c89dba508ab3e83ddef13c0832b4)
at revision `e211df377e49c89dba508ab3e83ddef13c0832b4`: `config.json`,
`preprocessor_config.json` and `model.safetensors` (1,737,705,492 bytes).
SHA256 checks cover downloads and existing files. The default directory is
`execution.models.directory/vitpose_plus_large/<revision>`; `vitpose_directory` overrides
it relative to the YAML. With `execution.models.download_missing: false`, all three
matching files must already exist. No remote Python code or pickle weights
are loaded for ViTPose. Only selecting this backend loads its assets.

Inference runs on `execution.gpu.device` in FP32, with at most `pose.estimator.vitpose_plus_large.batch_size` people
per batch (1..16; independent of the SapiensID embedding batch). Lower this
setting if GPU memory is tight. Cost grows with the number of people in a cue.
ViTPose heatmap peaks are clipped to [0,1] for the existing
`keypoint_score_threshold`; they are not calibrated probabilities and should
be tuned separately from YOLO scores. Missing face points in rear views are
allowed; increasing the number of accepted points does not prove better accuracy.

Switching the backend changes the person/body evidence contract. Run recognition
again on the selected scenes to collect ViTPose-based embeddings before using
the solver; retained face detections can be reused. Paths and pose batch sizes
do not invalidate embeddings. Model revision, weights and preprocessing do.
Accuracy on rear-view VTT thumbnails needs comparison on the operator's scenes.

Offline regression coverage includes the real Transformers processor and a tiny
random-weight model. To additionally exercise the pinned pretrained Large model
on CPU, set `STASH_AI_VITPOSE_SMOKE=1` and run
`python -m pytest -q tests/test_recognition_vitpose_smoke.py` (downloads ~1.8 GB,
including YOLO; no SapiensID identity checkpoint is needed).

## PMPose keypoints, presence and visibility

`pose.estimator.backend: pmpose` selects **PMPose 1.0.0** as a standalone
pose estimator. It replaces ViTPose/Sapiens keypoints and accepts person boxes
from YOLO, D-FINE-L, D-FINE-X or RF-DETR-XL. Choose the size with
`pose.estimator.pmpose.variant` in YAML or Tune Detection. Existing
configurations use `b`. All three sizes support RF mask-first, rotations,
masked retries and the same probability filters.

```yaml
version: 2
body:
  enabled: true
pose:
  estimator:
    backend: pmpose
    pmpose:
      variant: l
      batch_size: 1
      presence_threshold: 0.5
      visibility_threshold: 0.0
    keypoint_score_threshold: 0.5
  detector:
    backend: dfine_l
```

By default this integration uses **boxes only**, without segmentation masks,
SAM or the iterative BBoxMaskPose/BMPv2 pipeline. It does not inherit reported results for
the full masked pipeline. Evaluate overlapping people and profile faces on
your own VTT cues before replacing a working backend. Changing pose models
alone does not guarantee that a nearby person's ankle cannot be selected.

PMPose predicts three different per-point quantities:

| Setting / audit field | Meaning |
| --- | --- |
| `keypoint_score_threshold` / `keypoint_scores` | Predicted localization quality (expected OKS), not a heatmap peak or visibility probability |
| `pmpose_presence_threshold` / `keypoint_presence` | Probability that the landmark lies within the model crop |
| `pmpose_visibility_threshold` / `keypoint_visibility` | Predicted visibility of the landmark |

The point must exceed the configured thresholds and remain inside its person
box (the original detector box unless mask refinement admits an expansion).
A zero presence/visibility threshold disables that filter.
Visibility filtering defaults to disabled, preserving useful occluded-body
estimates. To omit hidden points, including an eye on the far side of a profile,
try `pmpose_visibility_threshold: 0.5` and inspect the audit; the prediction can
still be wrong. This filter applies to all 17 points, so it can also remove
occluded joints useful for body association. These thresholds need calibration
on your scenes. Scores are never substituted for missing visibility outputs.

Both recognition and audits use the same filtered COCO17 points. Detection
audit JSON retains all three score arrays in COCO order and labels
`keypoint_score_kind: expected_oks`; PNGs draw only retained points. The detector's
person score remains separate. Face association, SapiensID's 22-point input and
the independent body collection path keep their existing geometry rules.

First use downloads only the selected checkpoint from
[VRG Prague](https://huggingface.co/vrg-prague/BBoxMaskPose/tree/cfc89052cf16655a52889f1f4e1b866e74a6c19c/PMPose).

| Variant | File | Bytes | SHA256 |
| --- | --- | ---: | --- |
| `b` (Base) | `PMPose-b-1.0.0.pth` | 617,696,116 | `23b0c1896a3ba5fd802a1cef635a3dad598e85960de57a29815a5bb3dd3ce5f7` |
| `l` (Large) | `PMPose-l-1.0.0.pth` | 1,704,836,116 | `931b2f14486c199feee57714d6ab7e162fb904495050efa4d2142306395dc250` |
| `h` (Huge) | `PMPose-h-1.0.0.pth` | 3,259,992,404 | `ca3e5577839e5ce22390d1d6409241f61526346c80086d3ee1990b503dd93635` |

Every load verifies the size and SHA256 on the same file descriptor used for
restricted `weights_only=True` deserialization. Training metadata is decoded
into inert containers. A corrupt local checkpoint fails verification.

The default location is `execution.models.directory/pmpose_<variant>/<revision>`.
`pose.estimator.pmpose.directory` overrides it relative to the configuration YAML.
With `execution.models.download_missing: false`, place the matching checkpoint there first.
The inference adapter uses the existing PyTorch/NumPy/OpenCV dependencies;
MMCV, MMEngine and MMPose are not runtime requirements. Install the usual
CPU/GPU profile for your selected detector and identity backend.

Inference follows the pinned upstream architecture in FP32 by default, on `execution.gpu.device`,
with 192×256 RGB inputs, horizontal flip averaging and DARK/UDP decoding of the
first 17 of the checkpoint's 23 outputs. Contextual retries use the upstream
1.25 crop padding. `pose.estimator.pmpose.batch_size` counts people (1..16)
across frames. With `execution.gpu.pmpose_fused_flip: true`, a single forward
receives two views per crop. Disable it for two smaller forwards if memory is
tight. Start with a small batch when testing H.

Switching sizes changes the pose cache and evidence contracts. Recollect the
affected evidence before solving. Existing B caches keep their original keys.
Paths and batch sizes do not change contracts. Existing YOLO, ViTPose and Sapiens
contracts and the default backend remain unchanged.

Set `STASH_AI_PMPOSE_LH_SMOKE=1` for the L/H CPU smoke tests (~5 GB combined).
The B reference test runs with
`STASH_AI_PMPOSE_SMOKE=1 python -m pytest -q tests/test_recognition_pmpose_smoke.py`.
It downloads the ~618 MB model and a pinned sample image, uses fixed person boxes
and checks real pose inference against the upstream reference fixture plus audit
geometry. The fixture uses MMPretrain 1.2.0 and the pinned upstream PMPose head
and decoder with the same bbox-only input and flip averaging. Set
`STASH_AI_PMPOSE_DIRECTORY` to reuse an existing verified checkpoint directory.

## SAM-pose2seg masks, second PMPose pass and tight-box recovery

Both CPU/GPU profiles include the dependencies for this optional path:

```yaml
version: 2
body:
  enabled: true
pose:
  estimator:
    backend: pmpose
  detector:
    backend: dfine_x
  refinement:
    enabled: true
    mode: all
    expand_boxes: true
```

`SAM-pose2seg` is the pose-guided segmenter from BMPv2, built on SAM2.1. It is
not a new pose estimator and does not replace D-FINE. The first PMPose pass supplies reliable head, shoulder and hip landmarks.
SAM receives the full RGB cue and starts with `min_prompt_points` own points.
With `pose.refinement.recover_prompt_points` enabled, the first attempt for
an isolated person spans the available regions. A hip complements a head or
shoulder seed when the prompt budget permits. A mask missing all reliable hips or all reliable shoulders is
rejected. A retry targets the omitted region within the existing prompt and
decoder budgets. Exhaustion preserves the first-pass pose and records the
rejection without using the partial mask for body quality.

Recovery can use one immediately preceding VTT cue from the same continuous
shot when the boxes and a shared torso landmark establish a unique person.
A missing shoulder or hip region can trigger recovery even with enough face
points. For elbows and knees, a current local prediction must agree with the
preceding cue relative to the current shoulder or hip. Wrists and ankles also
require the same-side elbow or knee and its root. Face points require local
head support. Current crop, presence and flip gates still apply to those mobile
points. Only first-pass measurements are carried into the next cue. Every
temporal prompt actually sent to SAM must be rediscovered by masked PMPose
before the result can be used.

In Inspect Scene, select a body and open **Decision details → Pose landmarks**
to see the first-pass source pixel, failed prompt gates, selected SAM input
and final point for each COCO17 landmark. This requires a fresh recognition
run with prompt recovery enabled. The detection audit stores the same data
under `pose_refinement`. The `point_exclusions` field uses bit `1 << COCO_index` for
each failed gate. A temporal candidate was sent on the reported attempt only
if its index also appears in `prompt_indices`.

Each overlapping neighbour can independently supply up to
`max_negative_prompt_points_per_neighbor` exclusion points (default 1, 0 disables).
Foreign-core validation still checks all reliable foreign core points.

The first attempts can be batched across cues. A batched cue that needs retries
opens one additional SAM image context shared by those retries. The masked
PMPose pass runs only after the mask clears admission and conflicts. If two
people still share too many pixels, both keep their original poses and boxes.

The second PMPose pass uses upstream `MaskBackground(alpha=0.25)` preprocessing:
instance pixels are unchanged, background RGB is reduced to 75%, then affine
sampling and normalization are applied. The same flip averaging and COCO17
mapping are used as in the first pass. This is mask conditioning, not a hard
cutout or a post-hoc deletion of keypoints outside the mask.

With `expand_boxes: true`, the person box becomes the union of its original
bounds and the accepted mask bounds, clipped by the source image. It never
shrinks, which preserves space for occluded body parts. Expanded bounds feed
keypoint filtering, face association, body/face-associated collection, SapiensID
crops and audits consistently. The original detector score stays separate from
SAM's mask score. There is no second box NMS that could silently delete a person.

Admission rejects low-quality/empty masks, missing prompt support, masks covering
another person's reliable head/torso points, or excessive expansion. Defaults
limit union area to 2x the original area and extension on each side to 0.5x the
original width/height. Cleanup runs before prompt coverage and box expansion.
The second pose must retain at least the
configured minimum number of prompt landmarks inside the mask, with adequate
quality/presence and displacement within 15% of the original box diagonal
(minimum 3 px). If any admission gate fails, **both the first pose and original
box are retained**. Model errors, malformed outputs, missing dependencies or
invalid assets raise errors; they are not treated as successful refinement.

Tune `pose.refinement` on the same cue with `audit-detection --mask-view panels`
(raw SAM on the left, cleaned on the right) or compare profiles in Tune Detection.

| Artifact | Shipped YAML settings | Effect |
| --- | --- | --- |
| Isolated dots | `min_island_pixels: 8`, `min_island_fraction: 0.002` | Keep 8-connected components meeting the larger of the two area floors. The fraction uses the raw foreground area. An eligible wrist/ankle at the end of a supported limb can rescue a smaller tip. |
| Distant patch | `max_island_gap_fraction: 0.12` | Remove an unsupported component if its nearest edge is farther than 12% of the original detector box diagonal from every retained component containing an own prompt or reliable joint. Smaller positive values remove closer patches. |
| Patch on a thin bridge | `bridge_radius_pixels: 1`, `max_bridge_lobe_fraction: 0.12` | A square opening (side = 2 × radius + 1 source pixels) identifies lobes. A lobe and its bridge can be cut if together they occupy at most 12% of the largest opened lobe. Own pose support protects a branch. Regions linking two large cores are kept. Other pixels retain their original outline. |

For crowded cues, `min_limb_path_coverage` (0.75) controls how much of an
eligible elbow–wrist or knee–ankle path must touch foreground to rescue a tiny
tip. `min_limb_foreign_distance_pixels` (3) sets its clearance from rival core
points. `min_foreign_island_points` (2) controls when an exclusively foreign
island is discarded.

Zero disables the corresponding area floor or distance rule. Set either bridge
setting to zero to disable bridge pruning. Older YAMLs omitting these options
keep the previous 4 px / 0.001 area floors with distance and bridge pruning off.
Bridge pruning requires a distinct lobe at the selected radius. A broad spill or
a thin strand with no such lobe can remain in the mask.


`mode: all` also attempts recovery for isolated, tightly cropped people.
`mode: overlap` saves segmentation work by requiring intersection divided by the
smaller detector-box area to reach `overlap_threshold` (default 0.20). It cannot
repair an isolated person. Turning off `expand_boxes` still allows a masked
second pose but keeps the original point/crop boundaries. All tuning parameters
and their short descriptions are in `facial_recognition.yml`.

Detection audit JSON includes `pose_refinement` for every person: status/reason,
original and final bounds, SAM attempt count, final prompt indices/points, mask score and mask area when
admitted. Gray outlines in PNGs show the old box when it was expanded; the
normal person color shows the final box/pose. No masks are retained in the DB.
Pipeline profiling separates `pmpose_mask_refinement` (total, including nested
work) and `pmpose_masked_second_pass`.

On first enabled use, the adapter downloads the 357,549,748-byte
`SAM-pose2seg_hiera_b+.pt` from the pinned VRG Prague revision
`cfc89052cf16655a52889f1f4e1b866e74a6c19c`, with SHA256
`c89ee52fdc323f61ec5c52075d49bebb7b4e76f39b4e1e0c87b331bf0dcd3b98`.
It also downloads a small, per-file SHA256-pinned inference source subset and
license from BBoxMaskPose commit `49a070a6f8396147323b1c4959474077dbe2ce8e`.
The source manifest is bundled in `sam_pose2seg_registry.py`, so updater-based
installations include it without a separate JSON file or manual setup.
No OpenMMLab/training imports, Git installation, CUDA extensions or automatic
pip installation are needed. The existing CPU/GPU torch and torchvision profile
is reused. Source bytes are verified before imports; weights are hashed and
loaded from the same descriptor with `weights_only=True` and strict state keys.
The directory defaults to `execution.models.directory/sam_pose2seg/<revision>`; set
`refinement.directory` to relocate it. `execution.models.download_missing: false` requires
all assets already present. Existing corrupt assets are never overwritten.

Enabling refinement or changing its semantic settings invalidates person/body
and SapiensID identity evidence contracts; rerun recognition on affected scenes
before solving. Inactive refinement preserves existing contracts; relocating
assets and changing batch size do not change vectors' contracts. Refinement
settings are collection settings, not offline solver parameters.

The opt-in real CPU test runs both pretrained models:

```sh
STASH_AI_SAM_POSE2SEG_SMOKE=1 python -m pytest -q tests/test_recognition_sam_pose2seg_smoke.py
```

It downloads about 975 MB including PMPose; `STASH_AI_PMPOSE_DIRECTORY` and
`STASH_AI_SAM_POSE2SEG_DIRECTORY` can reuse cached assets. Offline tests cover
cross-person mask rejection, disconnected limbs, clipped box expansion,
second-pass drift, batching, failure cleanup and evidence invalidation. The
real-model smoke verifies execution, not accuracy on overlapping VTT people.
Benchmark representative audit cues before enabling this across a large library;
wrong initial poses can still produce wrong masks, and small thumbnails may not
contain enough detail to recover the limb.

## Duplicate PMPose detections before SAM

When two high-confidence person boxes describe the same subject, optional
`pose.deduplication.enabled: true` compares their **first-pass PMPose
points before SAM prompt selection**. It also works with refinement disabled.
It keeps the current box NMS threshold and makes no additional model calls.
The option is off by default and requires `pose.estimator.backend: pmpose`.

```yaml
version: 2
pose:
  estimator:
    backend: pmpose
  deduplication:
    enabled: true
```

Only in-box head, shoulder and hip points exceeding the independent
`min_keypoint_score`, `min_presence` and `min_visibility` gates (all `0.5` by
default) can support suppression. Anatomical indices must match; limbs and
nearest arbitrary joints are not evidence of a duplicate. Boxes must overlap,
but there is no high box-IoU gate. Matching requires at least
`min_shared_points: 4` agreeing points from **two of head/shoulders/hips**, with
`min_match_fraction: 0.8` agreement among all shared reliable core points.
Distances use the smaller original box diagonal and must be at most
`max_point_distance: 0.05` times that diagonal.

A head/shoulder/hip group with at least two shared points and median distance
above that limit vetoes suppression. Any shared reliable point farther than
twice the limit also vetoes it. Matching points must span at least the larger
of 10% of the smaller diagonal and twice the distance tolerance, so collapsed
or near-coincident skeleton points cannot manufacture support. No rule assumes
upright people, a head above hips, or a particular camera rotation.

Candidates are ranked by the sum of `score * presence * visibility` over
eligible core points, divided by nine: a coverage-weighted quality heuristic,
not a calibrated probability. Reliable point count and original candidate
index break ties. Only retained candidates may suppress another candidate;
suppression never propagates through a discarded candidate. Survivors keep
their original detector order, boxes and detector scores. Complementary body
fragments without shared core evidence are retained; this stage does not union
boxes or invent a combined skeleton. In SAM `mode: overlap`, eligibility is
evaluated on the surviving people.

The normal single-frame and batched paths, face associations and independent
body collection all consume the same surviving rows. SAM masks use the new
survivor indices; removed candidates cannot block prompts as foreign people.
Detection audits (including `--sweep` and `--mask-view off`) draw removed
candidate boxes as gray dashes and append reasons, box IoU and matched/shared
point counts. D indices refer to candidates after box NMS/score filtering;
P indices refer to surviving people. JSON `pose_deduplication` includes quality
scores, original bounds, normalized point distances, regions and D-to-P mapping.
All suppression explanations and up to 128 overlapping kept-pair explanations
are retained per frame; omitted/non-overlapping pairs have aggregate counts.
More than 50,000 greedy comparisons fails explicitly rather than silently
changing selection. Profiling records `pmpose_pose_deduplication` and
`pmpose_duplicate_people_removed`.

These gates are conservative heuristics, not a guarantee against two people
whose estimated cores coincide. Compare enabled/disabled results on crowded
and unusual-view VTT cues before using the setting broadly. Enabling it or
changing active settings invalidates person/body/identity evidence contracts:
rerun recognition on affected scenes. With it disabled, previous contracts
and detection behavior remain unchanged. These are collection settings, not
offline identity-solver parameters.

## Outside-box context and partial copied-pose recovery

Two opt-in options under `pose.deduplication` address displaced overlapping
boxes, such as a horizontal person below an upright person. They work with
PMPose, ViTPose++ and Sapiens in recognition, detection audits and Tune Detection.
They require `deduplication.enabled`, but do not require SAM or a second masked
pose pass. Existing configurations keep both options disabled.

```yaml
pose:
  deduplication:
    enabled: true
    box_context_retry: true
    box_context_retention: 0.25
    partial_pose_recovery: true
    partial_min_overlap: 0.1
    partial_point_distance: 0.035
    partial_min_shared_points: 3
    max_contact_attempts: 4
```

`box_context_retry` makes one alternative full-size image for a suspicious
person. Pixels inside its original detector box are unchanged. Outside pixels
are blended toward neutral RGB training means before the usual affine crop.
`box_context_retention: 0` removes outside context, `0.25` retains a quarter of
its contrast and `1` preserves it. The original box and coordinate transform
remain unchanged; this does not stretch the body. The other person is still
visible inside the shared part of the box. This option alone cannot separate
that shared foreground and can lose useful context from an inaccurate box.

`partial_pose_recovery` detects coincident anatomical chains (shoulder–elbow–
wrist or hip–knee–ankle) and torso fragments. A new pose-model attempt requires
at least three agreeing points on one chain or torso.
The overlap gate uses intersection divided by the smaller box area, independently
of `contact_min_iou`. The existing `contact_max_iou` upper gate still excludes
nearly identical boxes. Point distances use the smaller box diagonal, with a
2 source-pixel floor. Setting `partial_min_shared_points: 4` restricts partial
collision detection to the four-point torso.

For partial recovery, measured rival bone corridors are faded while independent
target head/torso points are protected. This is a geometric retry, not an
inferred instance mask: it never removes an entire neighbour box. With both
options enabled, the context-only retry runs first, followed if necessary by
this targeted retry with the same outside-box attenuation.

Acceptance requires distinct recovered landmarks, preserved reliable point
coverage and agreement with the target's independent original core. A completely
copied pose instead needs at least two newly reliable head/torso points in the
target box outside the peer box. Confidence improvement alone cannot establish
ownership. Candidates that copy any measured rival, drift from their own core,
or lose reliable points are rejected. Exhaustion/rejection preserves the input
prediction; these options do not invent missing joints or directly suppress a
person. Normal duplicate selection still follows, using accepted repairs.

With `partial_min_shared_points: 3`, the surviving poses also undergo a joint
ownership check before mask prompts are chosen. If two poses share a distinct
elbow and wrist (or knee and ankle), one may have a missing or out-of-box root.
The complete chain needs a unique owner with reliable head, shoulder and hip
measurements. Both detections remain available. On the weaker pose the copied
endpoints are withheld from prompt recovery, negative prompts and mask validation.
A lone hip near the owner's corresponding hip is also disputed when its score
is lower than the owner's hip and the copied endpoints, and it has no reliable
same-side knee. Other reliable core points protect the hip.

RF mask-first can also [verify a pair before rotations](../recognition-mask-gates.md#copied-contact-poses)
and protect confirmed owners after recovery. In the local soft-mask workflow,
`partial_pose_recovery` withholds unresolved chains even when the optional
mask-driven keypoint filter is off.

Tune Detection shows this decision in **After pose deduplication**. The detection
audit records `pose_deduplication.copied_fragments` with the surviving P indices,
original coordinates, scores, matching distance tolerance and any disputed hip.
An independent joint measured in a later pass can still be used. The existing
box overlap and point-distance settings apply. Updating from an earlier version
requires a fresh recognition run on the affected scenes to refresh these decisions.

Both options share `max_contact_attempts` with existing contact recovery and
consume the shared cue/scene refinement job budget. Accepted repairs reach SAM
and duplicate selection before a person can be discarded. No new model weights
or dependencies are needed. Audit JSON exposes `collision_recovery` attempts
with detector indices, mode, shared landmarks, acceptance and rejection reasons;
the audit legend includes the retry outcome. When refinement is enabled, these
records also appear in each surviving person's `pose_refinement` details.

Changing active recovery options changes the pose/person evidence contract;
rerun recognition on affected scenes before solving. Validate accuracy on the
same real cues with both options disabled/enabled: deterministic regression tests
cover the control flow and geometry, not pretrained-model accuracy on your data.

## Sapiens Pose keypoints

`pose.estimator.backend: sapiens` selects Meta's **Sapiens v1 Pose** as another
top-down pose estimator. It is separate from the SapiensID identity encoder and
from Sapiens2. Its dependencies are included in both CPU/GPU profiles;
no MMPose/MMCV installation is needed.

```yaml
version: 2
execution:
  models:
    download_missing: true
body:
  enabled: true
pose:
  estimator:
    backend: sapiens
    sapiens:
      variant: 0.3b
      batch_size: 1
      directory: ''
```

| `sapiens_variant` | Public Meta model | Download size |
| --- | --- | --- |
| `0.3b` (default) | [Sapiens Pose 0.3B](https://huggingface.co/facebook/sapiens-pose-0.3b-torchscript) | 1.32 GB |
| `0.6b` | [Sapiens Pose 0.6B](https://huggingface.co/facebook/sapiens-pose-0.6b-torchscript) | 2.65 GB |
| `1b` | [Sapiens Pose 1B](https://huggingface.co/facebook/sapiens-pose-1b-torchscript) | 4.68 GB |

Only the selected variant is downloaded, at a pinned revision, with size and
SHA256 verification before loading. The public Goliath TorchScript exports do
not require a Hugging Face token. Files are cached under
`execution.models.directory/sapiens_pose/<variant>/<revision>/`. `sapiens_directory`
overrides the directory relative to the YAML and must contain the selected
model's original `.pt2` filename. `execution.models.download_missing: false` requires an
existing verified file. A corrupt or different checkpoint is rejected rather
than overwritten. The upstream weights have a separate CC BY-NC 4.0 license;
see [third-party notices](../../THIRD_PARTY_NOTICES.md).

With the v1 default, YOLO supplies person boxes with its pose head disabled. Sapiens alone supplies
keypoints for those boxes, including people without a detected face. The model
predicts 308 Goliath landmarks; the adapter selects and reorders the matching
17 COCO body points (including wrists at Goliath indices 62 and 41). The other
landmarks are not retained. SapiensID still receives these 17 points plus the
five landmarks from the face detector; existing association, missing-point
filtering and audit overlays apply.

Both passes use the 768×1024 input, RGB training normalization and DARK/UDP
heatmap decoding. Contextual retries use the upstream 1.25 padded affine crop. Inference
uses FP32 on `execution.gpu.device`, without flip augmentation or compilation.
`sapiens_batch_size` bounds people per Sapiens inference, including across cues;
`pose.detector.frame_batch_size` continues to bound person-detector frame batches. Start with one person
per Sapiens batch: the 1K input and larger variants require substantially more
memory and compute than YOLO. GPU throughput and VRAM requirements depend on
the variant and other loaded models; no fixed capacity is assumed.

Heatmap maxima are clipped to [0,1] and are not calibrated probabilities.
Tune `pose.estimator.keypoint_score_threshold` independently for this backend. Changing
backend or variant changes the person/body evidence contract; run recognition
again on the selected scenes before solving. Changing Sapiens paths or batch
limits leaves evidence reusable. Existing YOLO/ViTPose contracts are preserved.

The regular tests cover geometry, channel mapping, batching, downloads, missing
faces, and a small real TorchScript model. The optional full pretrained CPU test
also runs YOLO detection, face association, 22-point SapiensID preparation and
audit export:

```sh
STASH_AI_SAPIENS_POSE_SMOKE=1 python -m pytest -q tests/test_recognition_sapiens_pose_smoke.py
```

This downloads the 0.3B model and YOLO, without the SapiensID identity encoder.
`STASH_AI_SAPIENS_POSE_DIRECTORY` can point the smoke test at cached weights.
Integration tests do not establish an accuracy improvement on rear-view VTT
thumbnails; compare those scenes with `recognition audit-detection`.

## D-FINE person detectors for Sapiens / ViTPose / PMPose

`pose.detector.backend` selects person boxes independently of `pose.estimator.backend`, which
selects keypoints. Version 1 defaults to `detector: yolo`.
To replace YOLO entirely while retaining Sapiens Pose:

```yaml
version: 2
body:
  enabled: true
pose:
  estimator:
    backend: sapiens  # or vitpose_plus_large
    vitpose_plus_large:
      batch_size: 4
  detector:
    backend: dfine_l  # dfine_l or dfine_x
    frame_batch_size: 4  # frames per detector batch; reduce for less VRAM
    dfine:
      directory: ''  # optional local folder containing all three files
```

| Selector | Pinned Transformers checkpoint | Weight download |
| --- | --- | --- |
| `dfine_l` | [D-FINE-L Objects365 -> COCO E25](https://huggingface.co/ustc-community/dfine-large-obj2coco-e25/tree/c89de47153e338c07cddc81fc21a776b97cbf75e) | 126 MB |
| `dfine_x` | [D-FINE-X Objects365 -> COCO](https://huggingface.co/ustc-community/dfine-xlarge-obj2coco/tree/15f18d917eaddcedf9e3ffb082adcfb97a0b2d4d) | 252 MB |

Install the updated CPU/GPU profile (Transformers >=4.53).
First use downloads `config.json`, `preprocessor_config.json` and
`model.safetensors` into `execution.models.directory/<detector>/<revision>/`.
Every file is checked against a pinned size and SHA256, including cached files.
`dfine_directory` overrides this directory relative to the YAML; with
`execution.models.download_missing: false`, all three matching files must already exist.
Only the selected variant is loaded, in FP32 on `execution.gpu.device`; there is no
remote Python code, pickle loading or separate backbone download.

D-FINE uses RGB frames resized to 640x640 and returns boxes in original image
coordinates. Only COCO person scores are considered. `pose.detector.score_threshold`
filters people, `nms_threshold` suppresses duplicate person boxes, and
`max_people_per_frame` caps the remaining results. NMS is explicitly applied
after D-FINE's end-to-end predictions to keep this application's configured
duplicate-suppression behavior. Other object classes do not consume the limit.
Scores need calibration on your scenes; they are not interchangeable with YOLO.

Finite proposals with non-positive width/height are discarded before NMS and
the result limit; a warning reports their count and first frame/query example.
NaN/Inf outputs are handled separately: only affected frames are retried once,
individually in FP32 on the configured device, preserving healthy batch results.
If the retry still contains NaN/Inf, inference fails with the tensor name, count,
frame/query/component and example value; it is never saved as an empty detection.
Frame indices are zero-based within the detector's input call, not scene cue IDs.
Incorrect tensor shapes fail immediately with expected/actual dimensions.
Autocast is disabled inside D-FINE inference. This recovery policy updates the
D-FINE evidence contract (v2); rerun recognition for affected scenes.

In this mode no YOLO model is downloaded, loaded or executed; `pose.detector.yolo.path` and
`pose.detector.yolo.sha256` are unused. `backend: yolo` with a D-FINE detector is rejected,
because D-FINE supplies no keypoints. Sapiens/ViTPose/PMPose supplies the 17 body points
used by recognition, independent body collection and both detection/alignment
audits. The existing crop-boundary filtering remains in place.

Switching detector/variant changes the person/body evidence contract; rerun
recognition on the selected scenes before solving/merging. Existing YOLO
contracts remain valid. Local paths and batch sizes do not change evidence.
Compare bounding-box coverage on your VTT frames with `audit-detection`; these
integration tests do not establish a quality advantage over YOLO.

The opt-in pretrained CPU smoke covers both variants (about 378 MB total):
`STASH_AI_DFINE_SMOKE=1 python -m pytest -q tests/test_recognition_dfine_smoke.py`.
Set `STASH_AI_DFINE_MODEL_DIRECTORY` to reuse the parent model cache directory.

## RF-DETR-XL person detector

`pose.detector.backend: rfdetr_xl` selects Roboflow's **detection XL** model
(126.4M parameters, 700x700 input), paired with `backend: pmpose`,
`vitpose_plus_large` or `sapiens`. It supplies person boxes to the existing pose
pipeline, including optional PMPose deduplication and SAM refinement.

RF-DETR dependencies are included in `requirements-cpu.txt` and
`requirements-gpu.txt`; no additional installation profile is needed.

```yaml
version: 2
body:
  enabled: true
pose:
  estimator:
    backend: pmpose
    vitpose_plus_large:
      batch_size: 1
  detector:
    backend: rfdetr_xl
    frame_batch_size: 1  # frames per detector batch (1..16); increase after checking VRAM
    rfdetr_xl:
      directory: ''  # optional folder containing rf-detr-xlarge.pth
```

The integration pins `rfdetr==1.11.2` and `rfdetr-plus==1.1.0` in both runtime
profiles, without requesting training/export extras or replacing the selected
torch build. The application updater refreshes the manifests but does not run
pip. Other detectors do not import either package. The v2 template defaults to
RF-DETR-XL; version 1 configurations keep their existing defaults.

First use downloads the official **505,646,472-byte** checkpoint to
`execution.models.directory/rfdetr_xl/<SHA256>/rf-detr-xlarge.pth`. The Google Storage
object generation and SHA256 are pinned in `rfdetr_registry.py`; cached and
downloaded files are checked. `rfdetr_directory` is relative to the YAML unless
absolute. With `execution.models.download_missing: false`, the matching local checkpoint
is required. An existing invalid file fails verification and is not overwritten.
No independent backbone download occurs. We construct the detection architecture
locally, then load the hash-verified file using `weights_only=True` and strict
state-dict matching. Only the generated empty keypoint-schema buffer is excluded
from persistence; no learned weights are omitted or randomly reinitialized.
The two expected upstream notices about positional encodings and patch size
skipping standalone DINOv2 weights appear only in verbose diagnostics (DEBUG
logging without a console report). This applies to RF-DETR-XL (patch size 20),
RF-DETR-Seg Large/XL/2XL and Keypoint Preview (patch size 12). Only the exact
notices for the selected architecture are filtered while building that model,
before the complete RF-DETR checkpoint is loaded. Other warnings and errors,
including weight-loading failures, remain visible.

Inference uses FP32 on `execution.gpu.device`, including inside an outer autocast
context. RGB pixels are scaled by 255, resized bilinearly to 700x700 without
antialiasing, then normalized with the upstream ImageNet mean/std. The pinned
checkpoint has 91 raw COCO slots: **person is category 1**, not index 0.
Person scores are selected before limiting results, so other classes and
alternative labels for a query cannot consume the people budget. Boxes return
in original cue coordinates and are clipped to the frame. Non-positive boxes
are discarded; malformed shapes and NaN/Inf fail explicitly instead of becoming
empty retained evidence.

`pose.detector.score_threshold`, `pose.detector.nms_threshold` and `pose.detector.max_people_per_frame`
apply as with the existing detectors. Although RF-DETR is an end-to-end detector,
this adapter applies the application's configured person-box NMS. Scores need
calibration on representative VTT cues. The shared single/batch paths, face
association, body collection and detection audit/sweeps consume the same boxes.
Changing detectors invalidates person/body/identity evidence; rerun recognition
before solving or merging. Local directories and batch size do not change those
contracts, and existing YOLO/D-FINE contracts remain valid.

RF-DETR-XL weights and `rfdetr-plus` use Roboflow's **Platform Model License 1.0**,
not the core package's Apache 2.0 license. Upstream documents a Roboflow account
requirement; see the [official model documentation](https://rfdetr.roboflow.com/latest/learn/run/detection/)
and [PML terms](https://github.com/roboflow/rf-detr_plus/blob/main/LICENSE).
This adapter runs inference locally and does not upload cue images.

The opt-in actual-checkpoint CPU test covers strict loading, people detection
and single/batched original coordinates:
`STASH_AI_RFDETR_SMOKE=1 python -m pytest -q tests/test_recognition_rfdetr_smoke.py`.
Set `STASH_AI_RFDETR_DIRECTORY` to an existing weight folder to reuse its checkpoint.
This smoke test does not establish better accuracy than D-FINE on intertwined people;
compare the detectors on the same cues using `audit-detection` sweeps.

## Shared geometry and existing YOLO configurations

Face/person association preserves the contained-face path: allow 5% of the
shorter face-box side as a boundary tolerance and require at least one usable
pose nose/eye inside the face box. Faces that protrude beyond that tolerance
can now use a landmark-supported partial-box path:

- At least 50% of the face-box area must overlap the person box.
- At least two distinct corresponding head landmarks must be usable: COCO
  nose/left eye/right eye map to the five-point face detector's indices 2/1/0.
- Every usable pair must fit `body.collection.max_head_landmark_error` times the shorter face-box side (default 0.20).
  One contradictory measured landmark vetoes the partial-box path. Missing
  points, points outside their actual crop/face box and collapsed predictions
  cannot provide the required support.
- Reciprocal uniqueness still applies across all detections, including rejected
  faces: no nearest-person fallback, confidence tie-breaking or eye swapping.

A fully contained side view can recover after a landmark mismatch when
ordinary association finds no candidate. This is limited to a single
isolated pose with no other face in its box and no competing person box
over the face. Crowded frames also require a separated mask. The nose
must project beyond the detector eye segment and all three pose offsets
must point back towards the other eye. At least one pair must lie within
0.20 of the shorter face side, none beyond one third. After subtracting
the common offset, the largest residual must be at most 0.12. This
calculation never changes the coordinates sent to the encoder.

The validated foreground must cover at least 80% of the face box and
connect the face centre, five detector points, five original head points
and both shoulders. Disabling `pose.mask.apply_to.contact_confirmation`
or choosing a tolerance below 0.20 turns off this fallback. The ordinary
partial-box and contact confirmation limits are unchanged.

This automatic policy applies to every detector/pose backend. It uses already
filtered pose points and does not relax confidence, presence or visibility
thresholds. The original person crop and face geometry are preserved.

The policy is included in person/body evidence fingerprints and model
provenance. After updating, `recognition run` recollects SapiensID evidence for
the selected scenes, including previously cached unavailable matches and
completed body cues, while reusing existing face detections and embeddings.
Subsequent runs reuse the new evidence. Older body banks remain conservative
competitors until recollected; they cannot train current cores. Offline
rebuild/solver work does not collect the new evidence, so run recognition first.

After a unique face/person association, landmarks outside the actual person
crop are marked missing (`-1,-1`), including face-detector points and coordinates
that round onto the excluded right/bottom edge in float32. They are not clamped
to the border. This applies to scan preparation, batched inference and alignment
audits, so a crop-boundary disagreement does not abort the scene. Malformed or
non-finite geometry still fails validation; ambiguous associations remain withheld.

To switch an existing installation, update **both** `pose.detector.yolo.path` and `pose.detector.yolo.sha256`
to the values above, or set both to empty strings to use the default model folder.
An explicit old path/hash remains YOLOv8n; it is not silently migrated. Its pinned
checkpoint is still downloaded when missing. Existing files are never overwritten
to switch models. Configurations that omit pose settings now select YOLO26m.

Changing the pose checkpoint selects a separate evidence contract. The next
`run` collects new person embeddings while reusing retained face detections.
Reports, merge planning, tune and replay select that same contract and do not mix
YOLOv8n and YOLO26m evidence. Explicitly selecting the old pinned YOLOv8n preserves
its existing evidence contract. This change does not undo historical merges or
establish accuracy on your scenes; recalibrate hybrid matching on labelled examples.

An optional real-weight CPU smoke checks download integrity, NMS selection,
COCO17 association and the exact 22-point audit input without fetching identity
weights: `STASH_AI_POSE_SMOKE=1 python -m pytest -q tests/test_recognition_pose_smoke.py`.

For an existing wb4m installation, set `variant: wb12m` and
`checkpoint_directory: ""` to download wb12m into its separate default folder.
To retain wb4m instead, explicitly set `variant: wb4m`; an omitted variant now
means wb12m. Explicit checkpoint paths are always respected: pointing wb12m
at existing wb4m weights fails verification with an actionable error, without
overwriting those files. With an empty checkpoint path, changing only the variant
automatically selects the corresponding folder.

The two variants have identical model.yaml files, so their weight hashes are
part of evidence selection. Changing variant collects separate person embeddings
on the next `run`; it reuses the face scan and does not mix embeddings across
variants. Existing wb4m evidence remains valid when wb4m is explicitly selected.
Reports, merge planning and replay only use the selected variant's evidence;
without it they report missing evidence. Changing models does not undo historical
identity merges. Matching thresholds remain uncalibrated defaults and should be
checked against labelled examples after switching variants.

The first full setup transfers about 52 MB of source, 1.53 GB of compressed model
weights and 49 MB of pose weights. Either identity variant expands to about 1.65 GB.
HTTP range requests select only the configured variant from the official
upstream Google Drive archive. If a proxy ignores ranges, the downloader streams
past the preceding archive bytes instead. Downloads show byte progress, use
temporary files and publish only after size/SHA256 verification. Interrupted or
invalid downloads are removed; a retry starts that missing file again.
Completed files are reused. Existing invalid files or modified source produce
an error rather than being overwritten.

For an offline installation, prepare those assets once, then set
`execution.models.download_missing: false`. Missing assets then fail with their path and
the disabled setting. Reading configuration, reports and replay do not download
SapiensID assets; `audit-alignment` needs pose only, without identity weights.

`run` collects missing current-contract features even when its face scan is
reused. It reopens the VTT source and associates retained face boxes with body
pose; it does not rerun the face encoder. All retained detections, including
rejected faces, participate in association ambiguity checks. Only faces already
accepted by scanning receive supplemental features. Body-only recognition and
rescuing rejected faces are outside this implementation.

Missing/ambiguous associations become explicit unavailable records. They are
cached for the same input contract. Inference failures propagate, preserve
previously completed cues and never become false negative identity evidence.
Each cue commits atomically. Changing pose settings creates a new contract and
allows unavailable associations to be measured again.

### Overlapping people and identity crops

Contested face assignments use anatomical landmark agreement and the margin to the
best whole-frame assignment without the chosen edge. A tie leaves the face unmatched.
A refined mask with measured torso support and separation from every overlapping
neighbour can retain an ambiguous body as an auxiliary query. It cannot establish
an identity. PMPose removes individual limb endpoints outside the accepted mask.

Set `pose.refinement.masked_identity_crop: true` with refinement enabled to test
neutral background pixels for separated, overlapping people. The identity-input
contract changes and affected body inputs must be recollected. Stored portrait
crops continue to use the source image.

## Alternative instance mask backends

`pose.refinement.backend` selects the mask model independently of the person
box detector and pose estimator. The default remains `sam_pose2seg`.

| Backend | Model | Download / requirements |
| --- | --- | --- |
| `sam3` | SAM 3 visual segmentation (Transformers `Sam3TrackerModel`) | Pinned `facebook/sam3` safetensors and processor; Transformers >=5.19. Requires approved Hugging Face access and `hf auth login` or `HF_TOKEN`. |
| `hq_sam2_large` | HQ-SAM 2 Hiera Large | Public checkpoint and SHA256-pinned inference source subset, downloaded automatically. No extra SAM package, Git installation or compiled CUDA extension required. |
| `rfdetr_seg_large` | RF-DETR-Seg Large, 504 px | Public SHA256-pinned checkpoint using rfdetr==1.11.2. |
| `rfdetr_seg_xlarge` | RF-DETR-Seg XL, 624 px | Separate pinned checkpoint using the same runtime. |
| `rfdetr_seg_2xlarge` | RF-DETR-Seg 2XL, 768 px | Separate pinned checkpoint using the same runtime. |

Merge into an existing v2 configuration:

```yaml
pose:
  mask:
    enabled: true
    backend: hq_sam2_large
    mode: all
```

Install either `requirements-cpu.txt` or `requirements-gpu.txt`. Assets download
on first inference into `execution.models.directory/<backend>/<revision>`;
`pose.mask.directory` overrides that directory. Existing assets are
verified before loading. `execution.models.download_missing: false` prevents
all downloads and requires the complete assets locally. SAM 3 access must be
approved at https://huggingface.co/facebook/sam3 before its automatic download
can succeed. Credentials remain in the Hugging Face login/token environment,
never in recognition YAML. No model or dependency installation occurs merely
by loading YAML or opening the editor.

SAM 3 uses positive/negative visual points on individual VTT images, without
propagating video state across cues. HQ-SAM 2 uses the same batched image/prompt
path as SAM-pose2seg. SAM 3 and RF-DETR-Seg process one image at a time and reuse
its features/instance masks for all people and retries. Their image batch size
is one regardless of `execution.gpu.sam_frame_batch_size`.

RF-DETR produces independent person instances. Refinement evaluates every
proposal above `min_mask_score` with the shared cleanup, configured
`min_prompt_coverage`, foreign-core and expansion checks before retaining up to
three candidates for joint ownership resolution. A cleaned instance must cover
at least one positive prompt and none of the negative prompts. It never unions
instances to cover a pose. Rejections retain the actual admission reason and
person confidence; `no_person_instances` means no proposal cleared the detector
confidence threshold. Selected query IDs are retained for exact mask replay.
Its `min_mask_score` is a **person
detection confidence**, not SAM's predicted mask IoU; recalibrate this and
`min_recovery_mask_score` when comparing models. Changing prompts can select a
different RF-DETR instance but does not redraw its boundary.

All backends retain common cleanup, foreign-core checks, competing-mask checks,
masked pose passes, body quality measurements, audit panels and Inspect Scene
mask retention. They work in Tune Detection using the same backend selector.
Switching backend invalidates body evidence; run recognition again before
comparing identities or using the solver. Unchanged SAM-pose2seg settings keep
their historical inference contract. These alternatives are experimental until
compared on representative overlapping VTT people; a successful model smoke
test verifies integration, not segmentation accuracy.

For an opt-in pretrained CPU integration smoke (including downloads), set
`STASH_AI_MASK_BACKEND_SMOKE` to one of the three new backend names and run
`python -m pytest -q tests/test_recognition_mask_backends_smoke.py`.
`STASH_AI_MASK_DIRECTORY` can point to existing assets. SAM 3 still requires
approved model access. The test checks loading, masks, alternatives and batched
API geometry on a synthetic image; use real audit cues for accuracy comparisons.

## RF mask-first recovery

For CIGPose-L, PMPose, ViTPose++ Large or Sapiens with an RF-DETR-Seg mask backend,
merge these keys into your existing `pose` section. The detector and estimator
can stay unchanged. Omitting `rf_mask_first` preserves the old inference contract.

```yaml
pose:
  mask:
    enabled: true
    backend: rfdetr_seg_large
    rf_mask_first: true
    rf_rotation: adaptive
```

The first segmentation runs on the whole cue. A global one-to-one assignment
uses box IoU, mask coverage, exclusive pixels, unambiguous face centers and,
when available, independently located joints. Each box can remain unmatched.
`rf_match_margin` compares the winning total with the best assignment excluding
that edge. Unresolved pairs can trigger one padded local segmentation retry
(`rf_local_retry`, `rf_roi_padding`). The crop must add distinct matches without
losing existing ones. Detector boxes keep their original coordinates.
For an already matched pair with a disputed shoulder and wrist over a
peer's leg, a single local crop can instead verify the boundary along the
selected sideways pose orientation. This requires adaptive or targeted
pose rotation and local retry. It does not enable full-frame segmentation
rotation. See [the ownership checks](../recognition-mask-gates.md).

For a matched person the first crop preserves foreground brightness, dims
background to `rf_background`, and dims exclusive rival pixels to `rf_rival`.
`rf_soft_masks` uses temporary uint8 probabilities where two masks overlap.
A margin below `rf_pixel_margin` excludes uncertain pixels from both retained
masks and consequently from masked sharpness. Only binary masks are persisted.
A distinct pair with little raw overlap can protect a duplicate-looking pose
from suppression (`rf_mask_dedup`). The normal negative prompt, cleanup and
cross-person checks still run. If a distinct mask has no reliable prompts, a
geometric interior point can validate a quality mask under the sparse recovery
score gate. It supplies no joint, masked second pass, encoder crop or contact
confirmation.

### Contact and inverted lifts

The five optional controls below are off by default. To test them with
RF-DETR-XL and a top-down pose estimator, merge the keys into the existing
`pose.mask` section. The example assumes a primary detector threshold of 0.55.

```yaml
pose:
  mask:
    enabled: true
    backend: rfdetr_seg_large
    mode: all
    rf_mask_first: true
    rf_seg_rotation_retry: true
    rf_recover_pair: true
    rf_single_box_risk: true
    rf_detector_retry_score: 0.45
    rf_limb_guard: true
```

| Control | When it acts |
| --- | --- |
| `rf_seg_rotation_retry` | After ordinary contact recovery fails, evaluate full RF segmentation at 90°, 180° and 270°. Return proposals to source coordinates before comparing them. |
| `rf_recover_pair` | In `all` mode with zero or one box, test two independent RF silhouettes as new pose boxes. Each needs two exclusive measured torso joints after deduplication. Keep the primary result if either fails. |
| `rf_single_box_risk` | A connected region covering at least 20% of one assigned mask far from the measured skeleton can trigger another check. Unresolved merges and recovered pairs missing shoulder or hip support stay query-only. No cut is inferred from this distance. |
| `rf_detector_retry_score` | With RF-DETR-XL in `all` mode, keep weaker candidates from the same detector pass. Try one overlapping pair when fewer than two people remain. A value of zero or a value at or above the primary threshold disables the trial. |
| `rf_limb_guard` | Check two separated masks for a forearm, upper arm, thigh or shin captured by the peer. An alternative must cover the original disputed segment. Unresolved cases lose separation credit and masked encoder input. |

A segmented pair needs support IoU of at least 0.75 with the original foreground
and at most 15% intersection over the smaller mask. The limb retry tightens that
limit to 5%. A measured segment needs seven of nine samples in the rival alone.
For an uncertain chain, both segments and evidence from the opposite side are
required to request review. The guard never assigns a rejected joint to a person.

The shared `max_retry_jobs_per_cue` and `max_retry_jobs_per_scene` limits apply.
Each rotated segmentation costs one job. Each new pair uses two pose jobs,
plus segmentation if no reusable pool exists. A mask-derived score is recorded
as `rf_segmentation`. A weaker box retains its detector confidence. Detection,
pose rotation, segmentation rotation and Negative Mask have separate controls.

In **Tune Detection**, search for the key in `pose.mask`, then use **Run detection**.
Inspect the RF-Seg views for raw query IDs, scores, shortlists and rejected
instances. A query ID belongs to one orientation only. Candidate phases show
validation failures before the final choice. The RF ownership decision shows
the accepted orientation, recovery outcomes and limb conflicts. A skipped
Negative Mask phase explains missing or ambiguous rival evidence. Capturing
the history uses the existing desktop memory and phase limits.

### Extra limbs and merged performers

The contact checks below are opt-in. Start with an existing RF-DETR-Seg
mask-first configuration in `all` mode. Merge the following keys into
`pose.mask`. The example uses the existing 16-job cue limit. It reserves
some of that allowance for checking ownership after initial pose rotations.

```yaml
pose:
  mask:
    rf_mask_first: true
    mode: all
    rf_contact_recovery: true
    rf_contact_profile: true
    rf_contact_roi_retry: true
    rf_contact_rank: true
    rf_contact_reserve_jobs: 12
    rf_contact_rtmo: true
    rf_contact_islands: true
    rf_negative_mask:
      enabled: true
      mode: adaptive
```

| Setting under `pose.mask` | Effect |
| --- | --- |
| `rf_contact_recovery` | Try one local split. Keep unrelated detections, confidences and masks. Require two independently confirmed poses within the configured person limit. |
| `rf_contact_profile` | Inspect cross-sections perpendicular to the hip-to-ankles direction. Three persistent bands can request verification. Missing or divergent leg evidence skips this test. |
| `rf_contact_roi_retry` | On contact evidence, search a padded RF crop at 0°, 90°, 180° and 270°. An overlapping weaker RF-XL box or one nearby face can justify a wider crop. The ordinary `rf_detector_retry_score` governs weak boxes. |
| `rf_contact_rank` | Compare both assignments using measured joints, limb coverage and rival evidence. For an existing pair, require an increase in exclusive support without losing a previously exclusive joint. |
| `rf_contact_rtmo` | Also verifies disputed joints using an independently anchored pair. When normal Negative Mask prompts fail, look for a distinct connected rival chain in unmasked RGB with RTMO-S. A visible leg can suffice. With crop retries, a smaller subject can also be checked in a local view. |
| `rf_contact_islands` | With RTMO and Negative Mask enabled, require agreeing rival evidence in two different orientations and four SAM decodes for a detached fragment. Protect components containing target measurements. |
| `rf_contact_parts` | On suspicious frames, run Sapiens2 Seg 0.4B once. Count distinct foot and face regions and penalize extra parts in split candidates. |
| `rf_contact_temporal` | Use continuous adjacent cues to protect currently measured segments in a subtraction or split. Shot changes, ambiguous anchors and missing current joints cannot supply evidence. |
| `rf_contact_mesh_mask_conditioning` | Supply per-person RF masks to SAM 3D Body when available. Off by default. Requires `rf_contact_mesh` and ANNY off. See [mask inputs](../rf-mask-recovery.md#conditioning-sam-3d-body-on-rf-masks). |
| `rf_contact_mesh` | Compare close RF pair rankings or veto subtraction of a well-supported limb with two body projections. Require distinct fits and disregard ambiguous shared pixels. |
| `rf_contact_mesh_pose_ranking` | Score SAM 3D Body fits against measured joints, limb directions and other visible people. Reject unreliable projections. Requires rf_contact_mesh with ANNY off. |
| `rf_contact_mesh_mode` | SAM 3D Body with mask conditioning. single uses one fit, adaptive retries suspicious fits, dual compares RF and box fits. Comparison includes pose scoring. One camera and encoder pass serve both variants. |
| `rf_contact_limb_width_check` | Inspect cross sections along measured arms and legs for persistent off-center widening. Triggers verification only. Works with a single visible limb segment. |
| `rf_contact_mesh_keypoint_prompt` | Retry a displaced SAM 3D Body fit with up to two reliable limb joints per person. Keep the original unless the fit improves without losing other measured joints. Requires rf_contact_mesh with ANNY off. |
| `rf_contact_mesh_rgb_verification` | Check SAM 3D joints against an unmasked RTMO-S view. Reuses a cached orientation or consumes one spare retry job. Skip ambiguous matches. Requires rf_contact_mesh with ANNY off. |
| `rf_contact_mesh_joint_ranking` | Evaluate mixed mesh pairs across all available variants. Penalize duplicate ownership of distinct measured joints. Requires rf_contact_mesh with ANNY off. |
| `rf_contact_mesh_multi_candidates` | Decode up to three distinct, well-supported mesh prompt sets within the cue budget. Requires SAM 3D Body and mesh candidate generation. Each mask must retain its own projection. |
| `rf_contact_parts_limb_check` | Use Sapiens2 upper arms, forearms, thighs and calves to check mesh alignment and find additional limb prompts. Requires rf_contact_parts. Only existing foreground can be removed. |
| `rf_contact_contour_edge_check` | Compare proposed Negative Mask seams with local RGB edges. Reject clear misalignment and break close candidate ties. Flat or very short boundaries abstain. |
| `rf_contact_mesh_temporal` | Check SAM 3D geometry with motion-compensated limb endpoints from adjacent cues in the same shot. Requires current joint evidence and unambiguous people. Requires rf_contact_mesh with ANNY off. |
| `rf_contact_mesh_fov` | Estimate the camera field of view from the whole cue with MoGe-2 ViT-S for SAM 3D Body. Off by default. ANNY ignores this setting. |
| `rf_contact_reserve_jobs` | Stop initial pose rotations when this many retry jobs remain. Applies with local recovery. Zero leaves scheduling unchanged. A weak unmatched primary keeps its rotations until there is an overlapping, well-supported earlier pose. Larger reserves can still skip useful rotations. |

When PMPose loses both eyes and the nose, RF contact recovery can check the
head after contact and limb verification finish. This applies to mask-first
soft masks in `all` mode with local retries, contact confirmation and
`adaptive`, `targeted` or `all` rotations. A single isolated, high-confidence
face must have its center and five landmarks in a validated foreground.
A disputed pose, a competing head or a merged silhouette blocks recovery.

The check first tries other admitted rotations already in memory. At most one
additional masked crop per cue can use a remaining shared job (`rf_head_retry`).
The eye direction sets the crop rotation. Only PMPose supplies joint coordinates
and confidences. The new view must repeat the original body anchors, measure
both shoulders and match the nose and at least one eye along a connected
foreground path. Only missing head measurements are copied. The original
face quality and final association checks still apply. Tune Detection shows
the attempt in the RF details. Use a fresh recognition scan to collect it.

A large mask alone cannot authorize a cut. The shape checks trigger additional
measurements and the existing SAM thresholds still apply. The local search keeps
two jobs for confirming both poses. With joint ranking enabled and at least
four jobs left, it reserves two for the runner-up before the first pair can
use optional pose rotations or SAM corrections. All optional checks share the cue and scene
limits. The reservation does not raise either limit. Each additional RF or RTMO
view costs one job. A pair of adjacent contexts costs two. Parts cost one job
and a two-body mesh fit costs two. Unavailable budget preserves the previous
result. Test both a crowded scene and a clean control before changing production
settings. Sampled joint coverage cannot certify the entire silhouette.

In **Tune Detection**, search for `rf_contact_` and use **Run detection**.
Inspect **RF ownership decision** and the individual crop previews. The notes
show the trigger, candidate count, skipped Negative Mask reason, remaining
jobs and the decision to keep or replace the original. A local query ID belongs
to its crop and orientation. Replaying a selected mask restores both in source
coordinates. History capture uses the normal preview memory limit.

#### Optional model setup

- RTMO uses the configured `rtmo_directory` or the existing verified RTMO-S
  installation. Prompted SAM uses the Negative Mask backend.
- Sapiens2 uses the Hugging Face Transformers Sapiens2 segmentation classes.
  A pinned `facebook/sapiens2-seg-0.4b` snapshot under
  `model_dir/sapiens2_seg/<revision>` is verified before use. The normal model
  download setting controls installation. The segmentation input is 512 by 384.
- With `rf_contact_mesh: true` and `rf_contact_mesh_anny: false`, the CUDA
  backend uses SAM 3D Body DINOv3. Install or update the GPU profile with
  `python -m pip install -r requirements-gpu.txt -c constraints/gpu-py314.txt`.
  Request access to
  [facebook/sam-3d-body-dinov3](https://huggingface.co/facebook/sam-3d-body-dinov3)
  and run `hf auth login` with the approved account or set `HF_TOKEN` in the
  environment. Keep credentials out of the recognition YAML.
- The first mesh fit in **Tune Detection** or **recognition run** downloads
  `model_config.yaml`, `model.ckpt` and `assets/mhr_model.pt` (about 2.81 GB)
  to `model_dir/sam_3d_body_dinov3`. It also fetches the two pinned Meta source
  archives (about 37 MB) into the `source` subdirectory. Existing valid files
  are reused. The loader checks sizes, SHA-256 digests and the YAML Git blob
  ID before loading. No separate Git checkout or Torch Hub download is needed.
- For offline use, copy that entire directory including `source`, then set
  `execution.models.download_missing: false` in `facial_recognition_execution.yml`.
  Missing or mismatched files produce a setup error. Choosing ANNY or disabling
  mesh fitting skips these downloads. Fitted surfaces only supply supporting
  evidence. They never add hidden pixels.

#### Model startup diagnostics

Use `recognition run --progress-style verbose` with your usual scene selection
to see the following diagnostics.

- RTMO-S uses the ONNX graph named `torch_jit`, including for optional RF
  contact checks. ONNX Runtime can insert copies between CPU and CUDA nodes.
  Their count alone does not measure the cost. The Python API filters native
  logs by severity, so normal output shows only errors and fatal messages
  from this CUDA session. Verbose mode restores the native warnings.
- SAM 3D Body loads a verified TorchScript MHR asset. PyTorch flags this
  format as unsupported on Python 3.14+. Keep the pinned GPU environment.
  Lightning also imports an optional FLOP counter. Missing Triton support
  for that counter does not affect inference. Model failures still surface.

SAM-pose2seg and HQ-SAM 2 run their image resize and normalization directly
in PyTorch. The loader skips scripting those transforms after checking the
upstream source hashes. Cached files stay unchanged.

#### Optional camera calibration for SAM 3D Body

In Tune Detection or under `pose.mask`, enable `rf_contact_mesh` and
`rf_contact_mesh_fov` with `rf_contact_mesh_anny` off. The first mesh fit
downloads the pinned [MoGe-2 ViT-S weights](https://huggingface.co/microsoft/moge-2-vits-normal)
and source archive (about 152 MB combined) under
`model_dir/moge_2_vits_normal` when `execution.models.download_missing` permits.
The weights use the CC BY-NC-SA 4.0 license. Check the terms before enabling.
Missing or corrupt local assets report an error when running offline.

One full-frame camera estimate serves all boxes in the mesh call and costs
one additional retry job. The **Mesh** preview shows horizontal field of view
and focal length. A nonpositive, nonfinite or unsolvable estimate falls back
to the original focal length of one image diagonal. Tight crops and unusual
lenses can bias a single-image estimate. Compare against the default on the
same cue before adopting this setting.

### Pose rotation

Weak, conflicting, copied or inverted poses and boxes at least as wide as
they are tall can trigger retries. Choose the search with `pose.mask.rf_rotation`.

| Mode | Additional views per candidate |
| --- | --- |
| `'off'` | None. Mask-first segmentation still runs. |
| `targeted` | Up to two, based on the torso, silhouette or detector box. |
| `quarter` | 90°, 270° and 180°. |
| `adaptive` (default) | Quarter turns plus the torso or silhouette axis, up to five. |
| `all` | Adaptive search plus ±45°, up to seven. |

For slower pose estimators, try `rf_rotation: targeted` under `pose.mask`
with `rf_mask_first: true`. A supported shoulder and hip on the same side
give a direction. The search skips corrections smaller than 45° and otherwise
tries the signed correction once. Points on a rival, copied torsos and poses
disputed by the verifier cannot supply that direction. If both sides are
available, their directions must agree.

Without a reliable torso, an elongated silhouette suggests two opposite
directions. The search drops the one close to upright, if any. Without a clear
axis, it tries both sideways views for a wide or square box and inversion for
a tall box. This reduces inference work but may miss a better pose or limb
visible only at an omitted angle. Switching modes changes the evidence
fingerprint when mask-first is active.

Trials are mapped back
to source coordinates and ranked using joint evidence, limb geometry, spatial
spread and ownership. Acceptance requires at least two supported joints, a higher score, no loss of supported
torso points and no increase in foreign hits. Ties keep the earlier pose.

After a rotation wins or a masked second pass is accepted, the estimator
compares each arm and leg with the preceding pose. A knee or elbow
moving more than `pose.mask.limb_drift_fraction` of the box diagonal
(default `0.08`) triggers this check. Set it to `0` to disable the check.
It reuses the measured poses and adds no model calls.

The hip or shoulder must agree within the configured limb peer tolerance.
The comparison checks joint confidence, available mask coverage along each
segment, competing limbs and changes in projected length. It allows bent
limbs and points newly visible outside the original box. A large move costs
more unless a verifier or adjacent cue supports it. A better score on an
unrelated joint cannot decide which knee to use. When both passes miss the
ankle, the visible hip and knee can still be compared.
Motion of the ankle or wrist alone leaves the selected limb unchanged.

Tune Detection shows the winning roll and any limbs taken from another
angle. The trace stores those exceptions in `rf_pose.limb_angles` and the
combined scores in `rf_pose.selected`. A masked retry records restored
indices in `restored_first_pass_joints`. Rerun `recognition run` for affected
scenes to refresh stored predictions after changing the setting.

Three extra features default to disabled. Enable each separately in Tune
Detection when testing its cost and quality.

| Key under `pose.mask` | Effect |
| --- | --- |
| `rf_keypoint_check` | Runs RF-DETR Keypoint Preview on the full cue, matches COCO17 observations one-to-one and scores agreement. `rf_min_score` gates people and joints. The primary estimator still supplies the final points. |
| `rf_sam_fallback` | Tries SAM-pose2seg once for a rejected or conflicting RF mask with real prompts. `rf_sam_score` gates this candidate independently. Prompt and pair checks still apply. |
| `rf_negative_mask.enabled` | Checks a merged RF proposal against two prompted SAM masks. Can run independently of `rf_sam_fallback`. |
| `rf_temporal_limbs` | Scores limb hypotheses using adjacent cues in the same scan and shot with an unambiguous torso match. With keypoint filtering, a current PMPose secondary peak can replace a foreign limb. No coordinates are copied across cues. Requires a VTT source. |

The verifier and fallback download their pinned models under the normal
model root on first use and honor the download policy. Their weights can
increase peak VRAM. Mask-first mode segments one cue at a time. It groups
initial poses across cues, then batches the admitted rotations in detector
order. With `pose.mask.apply_to.pose_refinement` enabled, supported
estimators also batch masked second passes across cues in the same window.
For example, four cues with two eligible people each can fill two Sapiens
Pose batches of four. The estimator's crop batch size limits each forward.
Increasing it leaves the number of crops unchanged. Setting
`rf_rotation: 'off'` disables rotated views and leaves the masked second
pass available.

Within a detector batch, `execution.gpu.sam_frame_batch_size` limits the
number of cues held together. Masks, conditioned views and rotation crops
share `execution.gpu.refinement_queue_mb`. An oversized cue or crop runs
alone. Bidirectional second-pass prompts keep the single-cue schedule.
Retries share `max_retry_jobs_per_cue` and
`max_retry_jobs_per_scene`. `rf_max_instances` bounds the early proposal pool.
The ordinary path handles excess detector boxes or frames where the dense
proposal budget (width × height × limit) exceeds 32 MiB for one-byte planes.
Temporary probabilities have a separate 16 MiB limit per encoding.

With `rf_temporal_limbs`, verified neighbours in the same scan, source,
shot and batch share one raw pose per cue. The current cue keeps its
mask-conditioned pose. Missing or uncertain neighbours still go through
the source reader. With `rf_sam_fallback`, all prompts for one cue share
a lazy SAM image embedding. The embedding is released before a second
pose pass.

### Negative Mask for overlapping people

With RF mask-first active, merge these options into the existing policy.

```yaml
pose:
  mask:
    rf_negative_mask:
      enabled: true
      mode: adaptive
      min_mask_score: 0.8
      max_removed_fraction: 0.5
      protect_own_keypoints: true
```

In Tune Detection, open `pose.mask.rf_negative_mask` and use **Run detection**.
Adaptive mode can correct an already accepted RF mask. Choose `rejected`
to try only eligible failures. The correction needs independent evidence
for both people inside the mask. The three source switches allow peer joints,
an unassigned face distinct from the target head, or an unused RF instance
without target joints. Without a clear prompt the RF result stands.

When head and torso points are insufficient, either person can supply a
measured hip and knee or shoulder and elbow on the same side. An ankle or
wrist can extend that pair. If both hips are hidden, two separate knee–ankle
pairs can also work. The segments must meet `min_limb_path_coverage` inside
the mask. A hip near the other person can confirm a leg, but only the
distinct knee and ankle are passed to SAM in that case.

Keep `rf_negative_mask.use_peer_keypoints` enabled to use the other person's
joints. The separate `negative_limb_prompts` option controls the initial
mask prompts. Tune Detection shows `limb prompts=target`, `rival` or `both`
when the correction uses this fallback. Body admission rules stay the same.

SAM-pose2seg receives the two prompt sets in opposite roles. The two decoder
jobs share the cue embedding and count against the retry budget. First use may
download SAM weights. The correction removes only rival pixels outside the
target SAM mask. Shared pixels stay with RF. Both scores, the removal limit,
protected joints and the normal admission checks must pass. The mask phase
shows the rival source and outcome. This procedure never creates a second pose.

With the inference cache enabled, a repeated scan can reuse final RF poses
and masks when all inputs are local to the cue. A change to a Kim blur
threshold alone can then avoid repeating segmentation. Temporal recovery,
phase inspection and mask tuning still replay their decisions.

To investigate a slow `Collect SapiensID evidence` phase, pass
`--profile-json` with a new output path to `recognition run`. With Sapiens
Pose, compare [batch utilisation and collection windows](benchmarking.md#sapiens-pose-batch-utilisation)
before and after the slowdown. For other estimators, enable
`execution.rebuild.profile` to include inference counters.
Compare `rf_rotated_pose` with `body_embedding` in the stage timings. Under `inference_profile.counts`, compare
`refinement_retry_jobs_rf_rotation` (requested crops within budget),
`rf_rotation_batches` (calls to the pose adapter), the estimator batch
histogram and `inference_pose_hits` (reused final poses). A cached result
can skip the neural network even when the adapter was called.
`rf_rotation_candidates` counts people meeting the retry criteria.
`rf_rotation_trigger_*` counts each reason, so one person can appear in
multiple counters. Compare `rf_rotation_evaluated_people` with
`rf_rotation_selected_people` to see how often a retry won. Missing counters
can mean zero events. `rf_rotation_targeted_upright` counts searches avoided
by the torso direction.

`rf_rotation_predict` covers the pose adapter inside `rf_rotated_pose`.
Sapiens Pose reports heatmap selection and padding separately. Host timings
can include waits for earlier GPU work. For a short CUDA diagnostic, enable
`execution.rebuild.profile` and set `execution.gpu.profile_every_n_batches: 1` in the execution YAML to collect
device timings under `inference_profile.cuda.stages`. Nested times overlap.

`rf_neighbour_reuses` counts avoided source lookups, and `rf_sam_encodings`
counts SAM image encodings during fallback.

To reproduce the still-image comparison, start with a configuration using
RF-DETR-XL and RF-DETR-Seg Large. The optional profile file includes the
larger segmenters, mask-first and an assisted run with both
`apply_to.pose_refinement` and `apply_to.keypoint_filtering` enabled.

```sh
python -m benchmarks.benchmark_dance_contact --config facial_recognition.yml --profiles benchmarks/data/dance_contact/rf_recovery.yml --output rf-results.json
```

Inspect per-photo `rf_recovery`, runtime counters, clean masks, correct joints,
partner-joint hits and missed people. Static photos cannot measure temporal
ownership. Compare adjacent VTT cues separately before changing a production
configuration. Switching the pipeline changes the body evidence fingerprint.

### Identity disagreements in RF recovery

The legacy `rf_single_box_risk` switch enables both checks. Set it to false
to control `rf_unsupported_area` and `rf_partial_pair_torso` independently.
Strong second-head and independent proposal evidence remains active on RF retry paths.
The optional `rf_separated_probe` retains alternate inputs for separated queries
and strict-face reference candidates. It leaves foreground enforcement in charge
when `foreground_probe` is set to enforce. Use off or audit to enable the paired
experiment. A new measurement needs an original scene scan.

Run `python -m benchmarks.rf_identity_queue report.zip --per-scene 4` to print
a bounded queue. Add `--detect config.yml` to evaluate dual SAM 3D Body fits
with and without FOV on original Stash frames. Start with a working RF contact
recovery and SAM 3D Body configuration. Empty mesh results mean the cue did
not produce a fit. Add `--risk-factors` for the four area and torso combinations.
CUDA intervals include waiting on the stream. Face associations are local
indices. Validate any change in identity on a separate recognition replay.
Mask agreement alone provides no independent identity vote.

Use `--after second.zip` to compare retained owner IDs and physical
conflicts after a separate run. Changed IDs describe churn, not corrected
ownership. The queue prioritises explicit disputes and simultaneous joint
claims. Their labels do not affect the detector or reference bank.

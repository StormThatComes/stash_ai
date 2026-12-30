# Local RF recovery and contact proofs

In all-box mode, RF mask-first may spend one existing local retry job on
a single unmatched, large enough detection when mask sharpness and KIM body
collection are enabled. The ordinary margin, ownership, crop replay and retry
budgets remain in force. No fallback fills a missing KIM measurement.

Collection failures include simultaneous caps, size, sharpness, pose, overlap
and association signals. These are measured checks, including checks that a
later query-only exception can resolve. The terminal rejection remains separate.
Local peer fractions are relative to the face and the head-to-shoulder band.
Even a small competing foreground hit retains its veto.

A shoulder-only temporal confirmation needs both independently verified sides
and stable shoulder positions. A gap over two seconds requires a higher score
and corroboration from the opposite side. A competing face still blocks.

## Following a retry to assignment

Run `python -m benchmarks.kim_retry_review report.zip` on a fragmentation export. Compare direct and peer-excluded retries by attempts, selected candidates, usable masks, measured KIM, collection and final membership. These are nested counts. A missing historical peer outcome remains unknown.

The separate KIM-only counts isolate cases where a missing body measurement was the sole collection failure. The linked subset requires an accepted face. A successful face assignment does not satisfy the body KIM gate.

## Generating a contact candidate from Sapiens2 parts

Under `pose.mask`, enable `rf_mask_first`, `rf_contact_parts`,
`rf_negative_mask.enabled` and `rf_contact_parts_candidates`. Use the adaptive
Negative Mask mode to check an already accepted RF query. All new options are
off by default. Tune Detection exposes the same settings.

A suspicious RF foreground can contain additional feet or faces even with
one detected person. Match both measured ankles to distinct foot regions
or the measured head to a face first. The interior of an unmatched region,
away from measured joints, provides a negative prompt. SAM receives the
owner's extremities and shoulders. With multiple negative prompts it may
retry with central joints. Each decode costs one shared retry job.

The candidate removes only connected portions of RF that SAM excludes and
that contain a rival point. It protects supported joints and links, cannot
grow beyond RF and must pass Negative Mask score, area, cleanup, ownership
and temporal checks. Large changes require direct SAM support for all
previously covered joints. On failure the ordinary correction path remains
available within the cue budget. The winning RF instance and prompts are
replayed without the parts model and checked against the recorded digest.
See `rf_contact_candidates` for attempts and `rf_negative.source` for selection.

## Generating candidates from projected meshes

Enable `pose.mask.rf_contact_mesh` and `rf_contact_mesh_candidates` with
RF mask-first and adaptive Negative Mask. Enable `rf_contact_profile`
for the extra-leg signal. `rf_contact_parts` contributes duplicate parts
signals independently of its candidate switch. `rf_contact_rtmo` can
identify a missing peer from unmasked RGB.

Each scan cue fits at most one group of one or two bodies. A distinct second
pose allows negative prompts inside the rival's exclusive projection. With
the default `strict` trigger a single body needs independent evidence of
extra legs, feet or heads, or confirmed widening. The generator takes
deep prompts beyond the padded owner. A proposal must retain at
least 90% of the covered owner projection as well as satisfying the ordinary
joint and mask checks. Neither backend paints the fitted body into RF.

* With ANNY off, SAM 3D Body DINOv3 runs on CUDA. After Hugging Face
  approval and login, the first fit installs missing weights and source
  archives when downloads are enabled. See [model setup](recognition/pose-backends.md#optional-model-setup).
* Set `rf_contact_mesh_anny: true` to use the ANNY CPU rig included in both
  runtime profiles. It fits an articulated template to measured
  COCO joints under weak perspective. It needs three visible shoulder/hip
  joints and five measured joints in total. Single-image depth and hidden
  limbs remain uncertain. ANNY needs more than a detection rectangle to fit
  a body. An unanchored fit supplies no candidate.

Each fitted body and each new SAM decode uses one shared retry job. When
a single-box rotated pair retry or an overhang-only local search is enabled,
the fit leaves room for three views, two pose checks and two ordinary SAM
decodes. If both generators produce valid alternatives, prefer fewer rival
prompt hits, then the higher SAM score and the smaller removal.
`rf_mesh_generation` records the source, budget and fit decision.

### Conditioning SAM 3D Body on RF masks

Enable `pose.mask.rf_contact_mesh_mask_conditioning` in YAML or Tune Detection
to pass RF masks alongside the original RGB frame and boxes. This option is
off by default and only applies to SAM 3D Body. It adds no segmentation model
or retry job. The **SAM 3D Body | RF mask inputs** phase shows the exact masks
passed to the estimator, in fit order.

For a single fit the input is the current RF candidate clipped to its box.
This can still include a neighbour inside that box. For two fits, each person
needs a separate mask. Shared pixels are excluded. When breaking a ranking
tie only pixels agreed on by both candidates can condition the fit. Negative
Mask checks use the mask before subtraction. Missing, duplicate, too small or
poorly anchored masks leave the entire fit on boxes alone. A partial pose can
qualify using legs and hips without visible shoulders. The mesh trace records
`mesh_conditioning` as `rf` or the reason for using boxes alone.

### Comparing fits

Each cue has one group of up to two people. The default `single` mode uses
one fit per person. The following example enables the additional checks on
a top-down pose estimator with an RF-DETR-Seg mask backend. Merge these
keys into the existing configuration. Tune Detection exposes the same
settings under **Pose → Mask**.

```yaml
pose:
  mask:
    enabled: true
    rf_mask_first: true
    rf_negative_mask:
      enabled: true
      mode: adaptive
    rf_contact_profile: true
    rf_contact_rtmo: true
    rf_contact_parts: true
    rf_contact_parts_candidates: true
    rf_contact_mesh: true
    rf_contact_mesh_anny: false
    rf_contact_mesh_candidates: true
    rf_contact_mesh_mask_conditioning: true
    rf_contact_mesh_mode: adaptive
    rf_contact_mesh_pose_ranking: true
    rf_contact_limb_width_check: true
    rf_contact_mesh_keypoint_prompt: true
    rf_contact_mesh_rgb_verification: true
    rf_contact_mesh_joint_ranking: true
    rf_contact_mesh_multi_candidates: true
    rf_contact_parts_limb_check: true
    rf_contact_contour_edge_check: true
    rf_contact_mesh_temporal: true
```

With a usable RF input, `dual` evaluates both the conditioned and box-only
hypotheses. `adaptive` adds the box-only hypothesis on duplicate-body
signals, a failed ownership check or a fit score below 0.78. Both modes
enable pose scoring. A missing RF input leaves just the box hypothesis.
The camera and RGB encoding are shared within the group. Each additional
pass costs one retry job per fitted person. Low budgets can skip a pass.
A keypoint correction reuses the selected group's embeddings and needs
improvement on the prompted joints without degrading the held-out joints.

The reviewer compares measured joints and limb directions, tests other
people's distinct landmarks and uses available Parts and RF support.
Independent RTMO-S measurements can challenge a joint from the masked
pose. Joint ranking can combine different variants for the two people.
Shared projections with insufficient exclusive support are discarded.
The temporal option needs ordered cues from the same shot. It checks
currently visible joints against motion-compensated neighbours. It does
not fill missing joints or link unrelated still images.

Width and duplicate-part signals request verification. They cannot
remove pixels on their own. At most three distinct mesh prompt sets
reach SAM. Each decode costs one retry job and must pass the usual
ownership and area checks. The RGB boundary check examines only new
cuts through old foreground. It abstains on short or low-contrast seams.
Inspect `rf_mesh_generation`, `mesh_scores`, `mesh_selected` and
`rf_contact_candidates` for component scores, skips and rejection reasons.

### Repeating the paired-photo comparison

Run from the repository root with a local dataset containing
`images/<name>.jpg`, `cache/<name>.json` with `dims` and `faces`, and
`points.csv` with columns `photo,person,n,x,y`. Supply ten visible
samples for A and B in EXIF-corrected image pixels after scaling the
long edge to at most 640 pixels. No photos or model weights are bundled.

```sh
python -m benchmarks.benchmark_mesh_contact DATASET --config RF_POLICY.yml --mode dual --output mesh-results.json
```

The live command requires CUDA and authorized SAM 3D Body weights.
It keeps the RF and pose backends in the supplied YAML. Both runs use
the same saved face detections, Parts, mesh generation, conditioning
and adaptive Negative Mask. The second enables all nine checks and
the specified comparison mode. It repeats detection and pose estimation
on the photos and records per-photo metrics, retry counts, elapsed time
including lazy loads, and peak CUDA allocation. Check the retry counts
to confirm that a second pass actually ran. Independent photos cannot
measure temporal accuracy.

For an offline check of an archive with `results/<name>_main.json`,
use `--reference-only` in place of `--config RF_POLICY.yml`. This only
rescores recorded masks. Both paths use the best distinct assignment of
admitted masks to the two people. A pass requires at least eight own
samples and at most one foreign sample. A spill means at least two
foreign samples. These sparse probes can miss changes between points.

### Inspecting the fit in Tune Detection

Run detection and click **Mesh** next to **Final result**. A shared
**Phase A/B** bar jumps to the same phase in both views. With separate
bars, use **Mesh** on the side you want to inspect. The button prefers a
valid projection. If none was captured it opens the attempted fit or a
**Contact Mesh skipped** phase with the reason and available retry jobs.
The mesh
phase uses cyan and amber for the fitted bodies, in fit order. These
are hypotheses before ownership checks, including fits subsequently
rejected. The edges are sampled from actual projected triangles.
The silhouette is the one rasterized for the check. Reviewed fits also
show the measured and projected landmarks, their offsets and the scores.
Use the phase controls to inspect RF, boxes, prompted and selected fits
when those passes ran.

Use **Next phase** to inspect Parts and Mesh candidate prompts and any
proposed masks. A red cross marks a negative prompt, a white ring a
positive prompt. The ownership phase reports rejection and budget
decisions. Navigation reads the bounded CPU snapshot without loading
weights or running detection again. Switching cues clears the preview.

### Trigger policy and mask anatomy

These settings can be edited independently in the Tuner. This example assumes
an RF-DETR-Seg mask backend and a top-down pose estimator.

```yaml
pose:
  mask:
    enabled: true
    rf_mask_first: true
    rf_contact_mesh: true
    rf_contact_mesh_preview: always
    rf_contact_mesh_trigger: sensitive
    rf_contact_mesh_candidates: true
    rf_negative_mask:
      enabled: true
      mode: adaptive
```

* `rf_contact_mesh_preview` defaults to `auto`. Select `always` and click
  **Run detection** to fit each remaining person, even with no peer or
  no retry jobs left. Extra fits appear as **Preview only** after the
  scan decisions. They cost model time in the Tuner and have a separate
  allowance. They do not change output masks, the scan budget or cached
  scan decisions. Backend requirements, RF frame limits and the phase
  history limit still apply.
* `rf_contact_mesh_trigger` defaults to `strict`. Select `sensitive` to
  investigate unsupported foreground without a peer and weak signals
  such as local overhang or a wide limb. The scan keeps its shared job
  limits and pose retry reservations. When candidate generation is off,
  spare jobs can still check a suspect final mask without editing it.
* `rf_contact_mesh_mode` still chooses how to compare RF-conditioned and
  box fits. It does not force the initial fit.

**Contact Mesh anatomy** overlays the final mask in purple and the projected
body in cyan. Red segments mark gaps between measured joints. Inspect and
the anonymous review expose the final `rf_mesh_anatomy` results. A check
needs at least five measured joints, including two shoulders or hips, and
a projection anchored to the person. The check ignores hidden endpoints,
short segments and uncertain shared pixels. Missing projected area alone
cannot invalidate a mask.

`coverage` measures the fraction of the projection covered by the mask.
`outside` measures the largest connected excess as a fraction of mask
area, with room for contour error and measured limbs. In pairs, only
exclusive rival pixels count. A gap requires strong support along the
projected limb but less than 60% support along the same mask segment.
Incomplete evidence is reported separately.

The additional correction path requires a connected excess of at least
12% and 32 raster pixels, without limb gaps. A SAM proposal must pass
all existing checks, reduce the excess by at least five percentage points,
lose at most three points of projection coverage and preserve supported
segments. An ambiguous rival among several detections permits inspection
only. No mesh can add pixels or reject an observation by itself.

### Occluded torso prompts

With mask-first RF, local retry, soft ownership and prompt recovery enabled,
a shoulder or hip that falls exclusively on another reserved silhouette can
invalidate two otherwise distinct people. Before validation, ignore the
displaced measurement on both sides. Keep its original coordinates for
diagnostics and set its confidence to zero. Never give it to the other person.

Both reservations must meet the stronger recovery floor. Require bilateral
shoulders and hips and a head on the uncontested side, and a hip with head
support or both hips and knees on the occluded side. A contested head, a
whole pair of shoulders or hips, competing owners, local mixed pools, negative
mask correction and reranking keep the original vetoes. All remaining mask,
quality and identity checks still apply. Inspect and the fragmentation export
show the excluded COCO indices in `disputed_torso` and the opposite count
in `opposing_prompts_removed`. The point remains disputed for contact review.
The pose and collection keys change. Raw instance proposals remain reusable.

### A measured torso outside the selected instance

In RF mask-first, all-person, soft-mask mode with local retry, prompt recovery
and masked KIM measurement, a final missing hip or shoulder region can trigger
one tight detector crop. This is a quality-mask retry on the same VTT cue.
It requires four independent pose points including three torso joints, a
unique global assignment, the recovery score floor and all original points
inside the cleaned instance. Existing ownership, negative prompts and the
shared retry and storage budgets still apply. An unchanged reserved query
which cannot possibly reach the omitted region can spend its next decoder
retry on this crop. A full-frame peer exclusion consumes another job. Any
remaining intersection prevents recovery. The crop is never a new person
or a second identity witness. The Inspect overlay and fragmentation export
show the prior rejection as `rf_torso_crop`. Backfill checks the exact mask
digest after resolving full-frame peers independently of local query IDs.

A crop that covers a missing torso region can also include another person's
arm or leg. When a measured elbow or knee enters the cleaned mask from a
measured shoulder or hip outside it, the nearby torso joint is disputed.
The existing limb peer distance and pixel floor set the tolerance in the
detector box. Only the crop retry is vetoed. The original mask rejection
is preserved alongside `rf_torso_crop_blocker=rival_limb` in diagnostics,
Inspect and the fragmentation export. This does not reject the face or
transfer the joint to another person. Refresh derived pose and body data
before comparing. Full-frame RF proposals are still reusable.

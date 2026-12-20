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

One cue can fit at most two bodies in one call. A distinct second pose
allows negative prompts inside the rival's exclusive projection. For a
single body we require independent evidence of extra legs, feet or heads
and take deep prompts beyond the padded owner. A proposal must retain at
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

### Inspecting the fit in Tune Detection

Run detection and click **Mesh** next to **Final result**. A shared
**Phase A/B** bar jumps to the same phase in both views. With separate
bars, use **Mesh** on the side you want to inspect. The button is active
when a run on that bar captured a valid projection. The mesh
phase uses cyan and amber for the fitted bodies, in fit order. These
are hypotheses before ownership checks, including fits subsequently
rejected. The edges are sampled from actual projected triangles.
The silhouette is the one rasterized for the check.

Use **Next phase** to inspect Parts and Mesh candidate prompts and any
proposed masks. A red cross marks a negative prompt, a white ring a
positive prompt. The ownership phase reports rejection and budget
decisions. Navigation reads the bounded CPU snapshot without loading
weights or running detection again. Switching cues clears the preview.

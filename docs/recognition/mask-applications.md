# Independent person-mask applications

`pose.mask` generates and validates one instance mask per selected person.
`pose.mask.apply_to` independently selects its consumers. It works with PMPose,
ViTPose++, Sapiens and mask-only RTMO, in recognition and Tune Detection.
FaceOcc and the body encoder's mandatory padding mask are separate mechanisms.

For masked sharpness and encoder input without changing the pose:

```yaml
pose:
  mask:
    enabled: true
    backend: sam_pose2seg
    mode: all
    apply_to:
      sharpness: true
      body_encoder_input: true
      pose_refinement: false
      keypoint_filtering: false
      box_expansion: false
      overlap: false
      body_admission: false
      contact_confirmation: true
```

These are strict YAML booleans. `mode` still selects `all` people or only
`overlap` cases; the backend, prompts, cleanup and mask-validity thresholds
live directly under `pose.mask`.

| Application | true | false |
| --- | --- | --- |
| `sharpness` | Mask interior after SapiensID preprocessing | Full real image area after SapiensID preprocessing |
| `body_encoder_input` | Neutral background in validated, separated body crops | Original crop pixels |
| `pose_refinement` | Masked second pose pass and dependent contact recovery | No mask-driven pose re-estimation |
| `keypoint_filtering` | Per-joint mask ownership/fusion and ownership fallback | Preserve selected pose predictions before ordinary estimator output filters |
| `box_expansion` | Union of original box and admitted mask extent | Original person box |
| `overlap` | Directional mask overlap with existing missing-mask fallback | Box overlap, ignoring own and peer masks |
| `body_admission` | Mask separation/conflicts may admit query-only bodies or reject observations | No admission/crowd-context decisions based on those mask flags |
| `contact_confirmation` | Validated masks corroborate independent face/body ownership evidence in crowded frames | Mask-based contact confirmation is unavailable; geometry and temporal checks still apply |

`sharpness: false` changes the measurement region; it does not disable the
threshold. `body.collection.min_sharpness` and `matching.body.anchors.min_sharpness`
continue to apply. Recalibrate their values when changing measurement regions.
Synthetic encoder background outlines and square padding never contribute to
sharpness. Measurements reflect the actual encoder input; replacing a textured
background can therefore remove its contribution when full-crop measurement is used.
Both regions use the [0–100 directional reblur score](sharpness.md); previous
Laplacian thresholds require recalibration.

A missing/invalid mask with masked sharpness selected has no valid sharpness
measurement and fails a positive sharpness floor. There is no silent full-crop
fallback. Positive masked sharpness floors require enabled masks and `mode: all`,
but do not require a masked second pose pass. With full-crop sharpness selected,
mask generation can be disabled entirely.

Encoder masking retains the conservative separated-person requirement of the
previous `masked_identity_crop` option. Missing/ineligible masks use the full
crop; `embedding_foreground` and `embedding_mask_reason` report that choice.
Pose refinement falls back to the preceding pose when its mask or second pass
cannot be admitted. Disabling `body_admission` never makes an invalid mask valid
for another consumer.

An accepted second pass can keep a better supported arm or leg from the
earlier pose. The same [limb comparison](pose-backends.md#rf-mask-first-recovery)
applies to RF rotation retries. It runs before optional joint filtering.
Set `pose.mask.limb_drift_fraction` to `0` to disable the comparison independently.

`contact_confirmation` defaults to `true` and is independent of both `overlap`
and `body_admission`. It does not alter pose points, sharpness or encoder input.
Masks must still be generated and valid, and original pose evidence must support
the face/body link. Missing masks, competing ownership and temporal identity
conflicts remain blockers. This switch controls confirmation after association;
it does not make landmarks inside a mask sufficient for initial face/body pairing.

For unchanged pose geometry, disable `pose.mask.rf_mask_first`, `pose_refinement`,
`keypoint_filtering` and `box_expansion`. Existing estimator score/presence/visibility filters and
ordinary deduplication still apply. Expanding boxes or changing a pose can
indirectly change face/body association and encoder inputs. There is no direct
mask-pixel face-association switch.

RTMO supports mask consumers but cannot run a masked second pose pass. Enabling
`pose_refinement` for RTMO is an error. Bidirectional borrowed prompts still
require an independent second-pass confirmation.

## Migration and diagnostics

Old v1 and v2 `pose.refinement` configurations remain readable. Exports and
`migrate-config` produce `pose.mask` with explicit booleans. Other existing
refinement parameters keep their names under the new group.

| Previous public field | Canonical field |
| --- | --- |
| `pose.refinement.masked_identity_crop` | `pose.mask.apply_to.body_encoder_input` |
| `pose.refinement.expand_boxes` | `pose.mask.apply_to.box_expansion` |
| `pose.refinement.generic_second_pass` | `pose.mask.apply_to.pose_refinement` for generic estimators |

Legacy PMPose always selected the second pass when refinement was enabled;
migration therefore exports `pose_refinement: true` for PMPose even when the
old generic-only switch was false. Existing mask sharpness, filtering, overlap
and body-admission behavior migrates to true. Specifying both an old field and
its new equivalent is rejected instead of selecting one by YAML order.

The bundled recognition and solver YAML files enable `contact_confirmation`
while retaining their other consumer choices, including `body_admission: false`.
To use the example above, change their `apply_to` values explicitly.

Fresh scans record the explicit contact switch. Older retained rows without it
retain the historical coupled `overlap`/`body_admission` interpretation; old
confirmation proofs cannot become current accepted evidence merely by loading
new defaults. Rerun recognition after updating. The inspector names disabled
controls separately for the selected person and peers, and suggests the contact
switch or fresh collection when the current YAML already enables it.

Tune Detection exposes `pose.mask` and `pose.mask.apply_to`. Phase notes and
retained body metadata record requested mask consumers and applied stages.
Masks can be retained for Inspect Scene even with full-crop sharpness selected.
Changed consumer settings invalidate affected body evidence; rerun recognition
for affected scenes before replaying identity/solver results. Raw model caches
remain reusable where their numerical inputs are unchanged.

### A second face in the same person box

During body collection a second accepted face normally blocks a shared pose.
With `contact_confirmation` enabled, an existing unique match can survive
when the unassigned neighbour has no candidate, its centre and five landmarks
miss the mask, and at most 5% of its rectangle touches the mask at the edge.
The assigned face needs all three corresponding head measurements within the
configured tolerance and at least 80% of its box on the validated foreground.
Its centre, all five landmarks, the pose nose, eyes, ears and both shoulders
must share a connected local mask path with consistent anatomy. A second
pose head in the mask or a missing measurement keeps the original veto.

The neighbour stays unassigned. The body records the fractions and neighbour
ID in `quality.mask_face_association`. An unmasked encoder can still see the
neighbour, so that body remains query-only. Run recognition again to collect
these links on selected scenes. Older evidence remains a frozen competitor.

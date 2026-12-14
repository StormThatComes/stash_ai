# Foreground sharpness

All face/body admission floors, anchor/query floors and portrait/reference ranking
by default consume one **0–100 directional reblur score**, with larger values indicating
more resolved detail. Motion blur and optical defocus lower the same score; an optional split estimator is described below and requires no additional model. This is an uncalibrated sharpness
measure, not a probability or an image-quality percentage.

## Kim blur for faces and bodies

`face.quality` and `body.collection` each have the following independent settings.
Kim applies in every sharpness mode. Face settings cover frontal and profile faces.
Body settings also apply to face-associated body evidence.

| Setting | Default | Effect |
| --- | --- | --- |
| `measure_kim_blur` | `true` | Require a complete Kim measurement and record its scores even when every Kim maximum is zero. |
| `max_kim_blur` | `0.0` | Upper bound on mean motion + defocus probability. |
| `max_kim_motion` | `0.0` | Upper bound on mean motion-blur probability. |
| `max_kim_defocus` | `0.0` | Upper bound on mean defocus probability. |

With Kim enabled, a missing or incomplete result rejects the sample as
`face_kim_blur_unavailable` or `person_kim_blur_unavailable`. All three maxima
use the range 0–1. Zero turns off that comparison only. Equality passes.

The selected `sharpness_mode` still determines which other scores to compare.
Skip unavailable scores, including when none of the active detail metrics
have enough support. Every available score must meet its enabled limit.
For example, if Directional is missing and `min_texture_sharpness: 10`,
a measured texture of 9 rejects the face. A texture of 10 or an unavailable
texture passes these two checks. A masked face never inherits missing scores
from the unmasked ellipse. When both Kim and a conventional limit fail, the
rejection reason identifies the Kim failure.

For both faces and bodies, legacy sharpness needs at least 16 interior
sample centers in a single tile. Smaller scattered regions cannot supply
this score. A measured zero on a flat tile with enough support still fails
a positive minimum.

The same rule applies to query and anchor floors on observations with a
complete Kim measurement. Other checks such as visibility and crop size
remain independent. Rerun recognition on affected scenes to apply this policy.
To restore the previous non-Kim evidence requirements, set
`measure_kim_blur: false` and all three maxima to zero in the corresponding section.

Inspect gives motion priority over defocus when both exceed their limits.
The combined blur state appears only when neither component exceeds an
enabled limit. Decision details show all failed limits. Inspect uses saved
scores to apply this priority to existing scenes without rescanning.

The detector reads natural RGB at source resolution up to a 256 px long side.
It averages the per-pixel probabilities over the subject. Faces use visible
FaceOcc support when visibility is active, or the fitted face ellipse otherwise.
Bodies use the valid person mask when enabled for sharpness, or the person box
when masking is switched off. A required mask that could not be measured is
reported as unavailable. Image padding and excluded background do not contribute.

Run recognition on the scenes you want to calibrate. Open **Inspect Scene →
Decision details → Kim blur** on a mixture of sharp and blurry observations.
The tab shows the recorded probabilities and the limits used by the scan. After
editing the YAML, reopen Inspect to compare the same scores with the new limits.
Green denotes sharp regions, orange motion blur, blue defocus and dark gray
excluded areas. Each preview cell shows the most likely class. Numeric scores
use the full probability maps. With `storage.retain_body_masks: false`, masked
body observations retain the scores only. The Kim tab reads these records without
model weights or VTT access. Rescan to apply changed admission limits.

The first inference downloads the authors' 128 MiB checkpoint and uses
`execution.gpu.device`. For offline runs, put the verified file at
`<execution.models.directory>/kim_blur/final_model.ckpt.data-00000-of-00001`.
[Checkpoint and SHA-256](../../THIRD_PARTY_NOTICES.md#kim-blur-detector)

## Updating an existing installation

The YAML names and numeric settings are preserved. **Recalibrate every active
sharpness threshold**; there is no conversion from Laplacian variance to the new
score. Legacy thresholds above 100 remain readable but reject every measured
sample. `face.quality.sharpness_metric: raw` and `normalized` are compatibility
aliases for the same score, including when `profile_min_sharpness` is set. The
metadata field `sharpness_normalized` is also an alias, not a second metric.

Run recognition for the affected scenes and refresh Inspect Scene. Face scan,
FaceOcc quality, body collection/projection and portrait policy versions change,
including when masks or all sharpness floors are disabled. Old body banks remain
recognizable as frozen competitors, not current evidence. Inference pixel caches
that do not contain quality measurements remain reusable. The merge solver must
use these fresh measurements; replay alone cannot recalculate sharpness from old
scalar scores.

Tune these settings separately for faces and bodies:

- `face.quality.min_sharpness` and optional `profile_min_sharpness`;
- `matching.face.samples.minimum.min_sharpness`;
- `matching.face.anchors.quality.min_sharpness`;
- `body.collection.min_sharpness` and `matching.body.anchors.min_sharpness`;
- `portraits.quality.min_sharpness` (a ranking preference, not admission).

Recognition measurements use the pixels presented to the identity encoder:
**112x112 aligned face inputs** and **384x384 square-padded SapiensID inputs**.
Face scanning reuses the prepared encoder tensor, including each recognizer's
channel order and normalization. SapiensID RGB and support masks share the exact
float bilinear resize, with no change to its interpolation/antialias settings.
Pixels are measured in ordinary gray intensity units, before normalization or
after reversing it; normalized model channels are not interpreted as gray.

The face visibility mask is projected from FaceOcc coordinates into the aligned
112px input, accounting for rotation, crop placement and pixel-center conventions.
All bilinear mask contributors must be valid. Body masks undergo the same square
padding and resize as the model pixels. Synthetic padding, mask holes and encoder
background-replacement outlines never count as resolved detail. Mask-consumer
switches remain independent; source pixel minimums remain source pixel minimums.

`sharpness` controls recognition admission and anchor/query gates. The separate
`portrait_sharpness` retains the existing portrait measurement (256px FaceOcc for
faces and source crop for bodies), so a good tiny encoder input cannot overwrite
the larger portrait's quality preference. This does not introduce a new portrait
rendering/quality algorithm. Legacy records without the separate field retain
their existing portrait behavior; refreshed observations store both values.

This input-space change requires another threshold calibration and recognition
rerun even if directional reblur scores were already collected. A small sharp
source can lose usable detail after enlargement; a larger mildly blurred source
can become adequate after reduction. Separate face/body thresholds still make
sense. Compare sharp and blurred **real VTT** examples when choosing floors;
synthetic tests verify regressions, not a universal threshold.

## Measurement

1. Apply mild 5x5 binomial smoothing and measure directional derivatives at
   0, 45, 90 and 135 degrees. Images are not resized by this metric.
2. Reblur those derivatives at two scales (5- and 9-tap binomial filters).
3. Compute local derivative variances in 32x32 tiles. Removing the local mean
   avoids interpreting a linear lighting gradient as an informative edge.
4. Estimate noise per tile using the mixed second derivative. Subtract its
   expected contribution using each filter's squared kernel norm. Ignore tiles
   without at least 16 supported samples and sufficient signal above noise.
   Exclude tiles where reblur increases energy by moving a neighbouring edge
   into the tile; that is a boundary effect, not evidence of blur.
5. Measure fractional energy loss under reblur, average the two scales, and
   use the lower quartile of informative tiles for each direction. The weakest
   informative direction determines the final score. An absent direction does
   not penalize naturally directional structure; a sharp patch cannot dominate
   through contrast or pixel count alone.

The complete 15x15 filter footprint must be inside the mask and real source
pixels. No zero-filled mask boundary, padding, masked hole or external texture
enters a valid sample. Small/thin regions with no full footprint have zero
supported pixels; flat or noise-only regions have no positive sharpness evidence.
The existing missing-mask policy and `pose.mask.apply_to.sharpness` switch remain.

NumPy and Torch use the same arithmetic. The primary FaceOcc measurements transfer scalar summaries for visibility and both
sharpness scales and a bit-packed 112px support mask for inspection and retry. Noise suppression always
runs; `quality_diagnostics` only controls retention of its diagnostic value.

Records include `sharpness_algorithm: foreground-directional-reblur-v1`, the
measurement region in `sharpness_method`, `sharpness_pixels` (supported centers),
`sharpness_contrast` and optional `sharpness_noise` (estimated measured-gray sigma).
Encoder measurements also include `sharpness_space: encoder-input-sharpness-v1`
and `sharpness_input_size`. Bodies retain source dimensions and the resize scale.
Face `crop_sharpness` remains the old rectangular Laplacian diagnostic and must
not be compared with the new thresholds. Body `crop_sharpness`, when a required
mask is missing, is the new full-crop diagnostic; it cannot admit that body.

This method does not guarantee correct ordering for every pair of unrelated
images. Strong compression/ringing, unusual textures, mixed blur and very small
visible regions can remain ambiguous. No sharpness metric can recover detail
that the crop does not contain.

The reblur principle is described by Crété et al., *The blur effect: perception
and estimation with a new no-reference perceptual blur metric* (2007),
[doi:10.1117/12.702790](https://doi.org/10.1117/12.702790). This implementation
uses local noise-corrected gradient energies and conservative directional pooling;
it is not the paper's original metric or a call to scikit-image.

## Multiscale detail and threshold inspection

Set `sharpness_mode: detail` independently in `face.quality`,
`matching.face.samples.minimum`, `matching.face.anchors.quality`,
`body.collection` and `matching.body.anchors`. Bodies use Directional. Faces can
use Directional and Fine texture. Frontal faces can also use Regional.
Every measured metric with a positive floor must meet it. With Kim off,
at least one applicable positive floor must have a score if any are enabled.
Equality passes. For
example, with Directional 8, Regional 15 and Fine texture 10, a frontal face
with only a Regional score of 15 passes. A measured Fine texture score of 9 rejects the same face.

A zero floor disables both the comparison and its measurement requirement. If
all applicable floors are zero, the observation passes the detail gate even
when all detail scores are missing. With Kim off and only Regional enabled at 15,
a frontal face needs a Regional score of at least 15. A profile skips this check.
With Kim off, an observation with enabled applicable floors and no supported
score for any of them fails with `detail_evidence_missing`.
The scalar `min_sharpness` and face scan override `profile_min_sharpness` have
no effect in this mode. Inspect shows which measurements could qualify, their
count, and the comparisons made. Rescan to apply new face or body collection
rules. Rebuilding can apply matching gates to measurements already retained.

The global multiscale Detail score remains available in Inspect as a diagnostic.
At the encoder resolution, two isotropic binomial smoothing scales (sigma
approximately 0.71 and 1.58 px) measure how much local gradient energy is
lost under additional blur. Each 32×32 tile needs at least 32 supported
centers with sufficient noise-corrected gradient energy. The median relative
energy loss across at least two informative tiles supplies the score.
A single textured region occupying one tile cannot supply a score by itself.
The stored tile count helps interpret smooth, tiny, or partly obscured inputs.

In **Inspect Scene** or **Inspect Performer**, select an observation and open
**Decision details → Sharpness inputs**. This loads its source crop, the measured
encoder luminance at native size, and the projected support. Amber shows the
filter margin and excluded pixels are dimmed. A face retry adds a view with
accepted edge centers overlaid on the same luminance. Faces use 112×112 and
bodies use 384×384 including the recorded padding and encoder masking. The
Sharpness tab opens with the same per-stage comparisons shown under the selected
observation. Each line names the measurement and compares it with that stage's
minimum. For example, a face retry with Focus 18 and Motion 80 fails a focus
minimum of 35 even if it passes a motion minimum of 60. The settings label
identifies the policy used for the comparison. The YAML paths and recorded
measurements, including the diagnostic portrait scores, appear in the Sharpness tab.

### Body edge width

Use `sharpness_mode: edge_width` independently at `body.collection` and
`matching.body.anchors`. The stage compares the measured interior width with
`max_edge_width_px`. A width equal to the limit passes. A larger width rejects
the observation at that stage. The default limit of 0 disables the comparison.
The default mode remains `legacy`.

The measurement uses the 384×384 SapiensID lattice. Within the foreground it
follows isolated brightness transitions and measures the distance between 10%
and 90% of the local contrast. It subtracts a shared local illumination slope
and checks noise, contrast, monotonicity and plateaus on both sides. A profile
and its smoothing footprint must fit entirely inside valid foreground pixels.
Each 32px tile needs two separate 4px cells. A direction needs three tiles
spanning at least three tile positions along one axis. When two or more
directions qualify, the result is the widest of their median tile widths.
This makes a supported direction of motion blur visible in the aggregate.

Bare skin, flat cloth, a small logo, missing masks and disabled mask use can all
leave the interior width unavailable. In this case the stage skips its sharpness
comparison. Pixel size, keypoints, overlap and other admission rules still apply.
There is no conversion between these widths and the 0–100 detail scores.

The outline has a separate diagnostic width. Its profiles cross the outer SAM
contour on source luminance before background replacement, within the real crop
footprint. A contour can belong to an occluding person. Only interior evidence
participates in admission, even when the outline is the only supported signal.

Rerun recognition to collect measurements for older scenes. In **Inspect Scene**
or **Inspect Performer**, open **Decision details → Sharpness inputs** to see
the selected edge centers, orientations and transition widths. The **Sharpness**
tab lists per-direction widths, center and tile counts and the limit applied at
each stage. Pixel overlays require retained body masks and the matching VTT cue.
Overlay widths are rounded to quarter pixels. Thresholds use the stored float.
The numerical measurements survive disabled mask retention. Compare several
sharp and blurred VTT crops at the same encoder scale when choosing a limit.
`python -m benchmarks.benchmark_body_edge_width` runs the paired blur controls
and reports availability alongside widths.

### Frontal face regional fine-detail floor

`min_regional_sharpness` checks how much fine detail survives in separate parts
of a frontal face. It is an applicable floor in `detail` mode. In
`split_with_retry` it supplements the active primary, retry or fallback score.
The shipped face scan template suggests **15**. The matching face floors default
to zero. Older configurations may specify a body Regional floor. Current body
admission ignores it and Inspect can still display historical region evidence.

Four ellipses on the aligned 112×112 input cover the eyes, nose and mouth.
Profiles skip this check. Measurement compares central-gradient energy before
and after a 3-tap binomial blur with local noise correction on both energies.
The full 5×5 footprint must have encoder support. A region needs at least 32
eligible centers covering at least 25% of its area and signal above the noise
floor. The score is the median across at least two informative regions (0–100,
higher is sharper). Sparse or old evidence cannot supply a Regional measurement. In Inspect,
**Decision details → Sharpness inputs** shows eligible centers and coverage.

### Fine texture across face regions

Set `min_texture_sharpness` under `face.quality`, `matching.face.samples.minimum`
or `matching.face.anchors.quality` with `sharpness_mode: detail` at that stage.
Zero disables this floor. When fewer than two regions are measurable, the
texture comparison is skipped. Kim or another enabled detail metric can supply
the required measurement. With Kim off and no other score, scan admission records
`face_detail_evidence_missing`.
A measured texture score below its positive floor gives `face_texture_sharpness`.

On the aligned 112×112 encoder luminance, sample 8×8 patches every two pixels
within each eye, the nose and the mouth. In profile, the projected landmarks
define one eye region, the nose and the mouth. Features projecting less than one
patch apart contribute at most one region. All 64 pixels in a patch must be
supported. A region needs at least eight patches and at least 25% of its possible
patch centers. Each patch loses its best-fitting brightness plane before a
2-D DCT. After local noise correction, its score is the fine-band energy as a
percentage of the combined medium- and fine-band energy. A well-covered, smooth
region can score zero. The region score is the median across its patches.
Use the median across three or four measured regions and the lower score when
only two are measurable. A sharp feature in just one region cannot carry the
whole face.

Rerun recognition to collect these measurements on existing scenes. Inspect's
**Decision details → Sharpness inputs** shows the score and patch counts for
each region and overlays the actual sampled centers. Calibrate on labelled
VTT observations from several scenes, including clear low-contrast faces,
profiles, occlusion and compression. The default is zero at all three stages.

### Directional detail floor

Set `min_directional_sharpness` alongside `sharpness_mode` at any of the five
stages above. It adds a 0–100 minimum in `detail` and face `split_with_retry`
modes. The latter compares the primary directional measurement even when the
focus/motion scores come from retry or the stage falls back to legacy.
The shipped face scan template sets the floor to 8 as a starting point for
calibration. A missing setting or a floor of 0 disables the numeric cutoff.

Within the existing foreground footprint, the estimator measures the fine
gradient along 0°, 45°, 90° and 135° and smooths each gradient along the same
axis. Each tile score is the relative loss in noise-corrected energy. A
direction requires two separate informative 32×32 tiles with at least 32
eligible centers each. The directional score is the median across those tiles.
With exactly two tiles it uses the higher score so a single soft tile cannot
trigger rejection. The lowest supported directional score is compared with the
floor. For example, 0° means brightness changes measured along the horizontal
axis. The reported count is the number of informative tiles on that axis.

On a smooth brightness ramp, reblurring can leave the gradient unchanged.
Energy entering a tile from its neighbours can also cancel the loss. If the
weakest direction has exactly zero loss after clipping, recognition records
the score and angle as `null` and keeps the tile count for diagnostics.
Inspect and replay treat an older directional score of `0` the same way.
Every positive score, however small, still has to meet the configured floor.
This rule applies only to Directional. With Kim enabled, a complete Kim result
is still required and all other available scores are checked. Rerun recognition
on affected scenes to reconsider previously rejected observations.

Inspect Scene and Inspect Performer show the score, angle and tile count. When
every direction has insufficient support or an older observation lacks this
measurement, Directional cannot supply evidence for detail admission. With Kim
off, a body with a positive Directional floor requires this measurement. In
split_with_retry the extra check is skipped. Rescan the scene to record directional
evidence for older observations. Calibrate on several scenes including clear
small faces and profiles as well as examples of motion blur.

For faces, recognition retains the projected support, transform, and an 8-bit display
digest. A compressed correction preserves any difference when the recognizer's
alignment differs from the standard warp. For bodies the inspector reconstructs
the support and encoder pixels from the recorded resize and the observation's
retained SAM mask when needed. It verifies both against the scan digests.
Mask-dependent body previews follow
`storage.retain_body_masks`. The inspector loads the verified VTT cue
on demand and checks the reconstructed luminance before displaying it. Earlier
observations without this evidence require a new recognition scan. Regenerate
the scene if the VTT source has changed.

Run `python -m benchmarks.benchmark_detail_sharpness` to compare detail,
legacy, and a masked variance-of-Laplacian reference on fixture faces and
bodies with controlled blur. It reports paired ordering, coverage and
cross-photo ordering for each metric. These crops have no human quality labels.

## Optional focus and motion thresholds

At `face.quality`, `body.collection`, `matching.face.samples.minimum`,
`matching.face.anchors.quality`, and `matching.body.anchors`, the following fields
are available (values below are illustrative, not calibrated defaults):

```yaml
sharpness_mode: split
min_sharpness: 10.0        # fallback when the split measurement is unavailable
min_focus_sharpness: 40.0
min_motion_sharpness: 60.0
```

The default is `sharpness_mode: legacy`, with both new floors zero. Legacy scores
and decisions are unchanged. Each stage selects its own mode. On a reliable
measurement, split mode replaces that stage's legacy floor with the two component
floors; both must pass. Other stages still apply their own configured gates. For
example, switching scan admission alone does not disable a legacy anchor floor.
A face profile override applies to the legacy fallback only. Portrait ranking
continues to use the separate portrait-scale score, not these recognition gates.

`focus_sharpness` estimates isotropic softness and `motion_sharpness` estimates
directional smear. Both range from 0 to 100, with higher meaning sharper; neither
is a probability, a percentage of image quality, nor convertible from the legacy
score. Motion and defocus may coexist. The method cannot establish the physical
cause of blur: resizing, complex camera motion, texture and compression can
produce ambiguous or misleading evidence. Real VTT calibration is required.

Both the primary estimate and four-direction face retry use median tile widths
in each direction. They refit the covariance with each occupied tile omitted
in turn. Every refit must remain valid and the full span of each score, including
the original fit, must be at most 15 points. An unstable fit leaves both
components unavailable and the existing split fallback applies.

The optional estimator fits an edge-spread covariance from four supported edge
normal directions. It samples monotonic edge profiles within the same eroded
foreground support, rejects oscillating/ringing profiles, requires local signal
above noise, and pools widths from multiple tiles before fitting isotropic and
directional components. All four directions use the same 10px profile span and
1px Euclidean spacing, with bilinear interpolation for diagonal samples. Earlier
`edge-spread-covariance-v1` profiles reached sqrt(2) times farther diagonally,
including more unrelated texture and often failing the consistency check.
The equal-span correction does not lower the acceptance requirements: each
direction still needs at least 8 reliable edge centers in at least 2 tiles,
a valid covariance, and a relative fit residual below 0.30.

`sharpness_confidence` is a fit-consistency indicator,
not a calibrated probability. Unsupported, noisy, tiny or one-direction patches
produce `focus_sharpness: null` and `motion_sharpness: null`; missing evidence is
never represented as perfect quality. Strong mixed blur may also be unavailable.
Confidence is `1 - residual` for a supported fit and zero for an unavailable
estimate. **Zero confidence does not mean zero sharpness.** Split gates require
confidence at least 0.60 and two finite component scores; otherwise they use
`min_sharpness`. The implementation shares NumPy/Torch arithmetic and transfers
23 scalar summaries per image including the detail score, tile count and jackknife ranges.

Inspect Scene/Performer Details includes a separate **Sharpness measurements**
section and a **Sharpness** tab in Decision details: detail and legacy scores, both split components, confidence, estimator version, measured input size and
region, supported pixels, edge/tile counts by direction and fit residual. Each
stage's gate notes distinguish configured legacy mode, active split components
and legacy fallback. The PNG/JSON admission exports include the same diagnostics.
Unavailable estimates retain one of these causes:

- input too small or no complete foreground footprint;
- too few reliable edges or tiles in one or more directions;
- invalid fitted covariance, inconsistent directional widths or an unstable spatial fit;
- required foreground mask unavailable.

Old measurements without a retained cause explicitly say it is unknown; Details
cannot infer a cause or recompute confidence from an old scalar. After updating,
rerun recognition and refresh the inspector. The scan and body contracts
invalidate v1 split measurements even when masks or quality floors are disabled;
previous body banks remain frozen competitors.

For a reproducible natural-texture availability probe, run
`python -m benchmarks.benchmark_split_sharpness`. It measures fixed head crops
and person boxes from the existing dance-contact photos. These are approximate
encoder-sized crops, without face alignment, FaceOcc or SAM. This checks
availability on varied textures, not blur classification accuracy or calibrated
thresholds for real VTT crops.

Tune Detection exposes the mode and thresholds in face quality/body collection.
In split mode its final-result caption shows both measurements and failed blur
gates, with the reason when the split estimate is unavailable. Face previews use an aligned 112px **ellipse mask**, without loading
FaceOcc, and are labeled accordingly; production FaceOcc masking can give a
different result. Body previews use the same encoder-size preparation and mask
policy as recognition. Detection remains unfiltered in the tuner. The preview
runs when detail or a split mode is selected, and is not persisted as recognition data.

The merge solver replays the configured gate using retained measurements. It
can search component floors for active split modes. It cannot infer missing
components from a scalar. Rerun recognition when the scan policy changes or
the observations predate the required measurements.

### Sparse edges on faces

On an aligned 112px face with insufficient edge support or no complete 15×15
interior, recognition also measures the directional profiles using their exact
foreground footprints. Each contributing bilinear tap, the 5×5 smoothing
neighborhood, gradient neighbors and local noise samples must be supported. The
retry keeps the four-direction edge, tile, noise and fit criteria. For exactly
three supported normals it reports diagnostic ranges across fits that omit
each spatial tile, when all fits have valid spread.

Open **Inspect Scene → Decision details → Sharpness** to compare the encoder
measurement with the 256px portrait measurement. Failed primary fits with a
retry show the projected foreground mask and the accepted edge centers colored by
normal direction. The ranges describe sensitivity to the available tiles.
By default these retries are diagnostic. To use the full four-direction retry
for a face gate, set `sharpness_mode: split_with_retry` at that stage.
`face.quality` controls scan admission, `matching.face.samples.minimum`
controls query admission and `matching.face.anchors.quality` controls the
additional anchor cut. Set the desired `min_focus_sharpness` and
`min_motion_sharpness` at each stage. A zero component floor is disabled.

The primary estimate has priority. On a sparse primary fit the gate can use the
retained 112px masked retry if all four directions meet the edge and tile counts
and the covariance and spatial stability checks passed. The same component
floors apply to either fit. Other rows use the existing overall floor, including
any applicable scan profile override. Three-direction ranges and the 256px
portrait measurement remain diagnostic. Inspect shows which measurement supplied
each gate. The tuner labels its ellipse-only preview. There is no additional
inference for this mode.

Changing scan admission requires a new recognition scan. Query and anchor replay
can use four-direction retries from the spatial-stability estimator. Earlier retries fall back. Rows without a usable retry use
their primary estimate or overall fallback.

### Calibrating on labelled VTT observations

From Inspect Scene, label individual observation IDs for face and body separately.
Include visibly sharp profiles and difficult masked examples, including rejected
observations with valid measurements. Reserve entire scenes for evaluation.
A CSV can contain either kind or both. The accepted labels are `sharp`,
`sharp_profile`, `motion`, `defocus` and `mixed`. For example:

```csv
kind,observation,label,partition
face,<face observation ID from scene A>,sharp_profile,train
face,<another face ID from scene A>,motion,train
face,<face observation ID from scene B>,sharp,holdout
face,<another face ID from scene B>,defocus,holdout
```

Run from the repository root:

```shell
python -m benchmarks.calibrate_sharpness recognition.sqlite labels.csv --config facial_recognition.yml --max-sharp-reject-rate 0.05
```

The command opens the specified recognition database read-only. It requires masked
encoder measurements and both sharp and blurred examples in each partition per
kind. It compares current scan/collection settings with fitted overall, split and detail
floors and the body edge-width limit. For detail it fits the applicable Directional
and Regional floors jointly. For face labels with measured texture in both
training classes it also reports `detail_texture`, jointly fitting all three
floors under the same sharp-rejection budget. Compare both reports on held-out
scenes. Calibration applies the same shared evidence rule as scan admission.
The `texture_support` counts show how often this measurement was available.
The search uses integer floors from 0 to 100. Within each training branch
(overall fallback or joint focus/motion), it maximizes rejected blurred examples
under the sharp-rejection budget. Ties favour fewer rejected sharp examples and
then lower cutoffs. The tool preserves the configured floors in branches missing
either class. `fitted` lists only the floors supported by the training labels.
The configured face profile override stays fixed.

On the held-out scenes, inspect rejected/total counts by label (especially
`sharp_profile`) and sample counts by measurement source. The budget governs
training and does not guarantee a held-out rate. These counts describe the
sharpness gate alone. The report writes to stdout and leaves the YAML intact.

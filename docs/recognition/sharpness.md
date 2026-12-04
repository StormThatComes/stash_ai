# Foreground sharpness

All face/body admission floors, anchor/query floors and portrait/reference ranking
by default consume one **0–100 directional reblur score**, with larger values indicating
more resolved detail. Motion blur and optical defocus lower the same score; an optional split estimator is described below and requires no additional model. This is an uncalibrated sharpness
measure, not a probability or an image-quality percentage.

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
sharpness scales. The face-only retry described below also uses a packed mask. Noise suppression always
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
17 scalar summaries per image (including reason, fit residual and directional
support).

Inspect Scene/Performer Details includes a separate **Sharpness measurements**
section and a **Sharpness** tab in Decision details: all three scores, confidence, estimator version, measured input size and
region, supported pixels, edge/tile counts by direction and fit residual. Each
stage's gate notes distinguish configured legacy mode, active split components
and legacy fallback. The PNG/JSON admission exports include the same diagnostics.
Unavailable estimates retain one of these causes:

- input too small or no complete foreground footprint;
- too few reliable edges or tiles in one or more directions;
- invalid fitted covariance or inconsistent directional widths;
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
runs only when split mode is selected, and is not persisted as recognition data.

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
and the covariance fit succeeded with residual below 0.30. The same component
floors apply to either fit. Other rows use the existing overall floor, including
any applicable scan profile override. Three-direction ranges and the 256px
portrait measurement remain diagnostic. Inspect shows which measurement supplied
each gate. The tuner labels its ellipse-only preview. There is no additional
inference for this mode.

Changing scan admission requires a new recognition scan. Query and anchor replay
can use already retained four-direction retries. Older rows without a retry use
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
kind. It compares current scan/collection settings with fitted overall and split
floors. It searches integer floors from 0 to 100. Within each training branch
(overall fallback or joint focus/motion), it maximizes rejected blurred examples
under the sharp-rejection budget. Ties favour fewer rejected sharp examples and
then lower cutoffs. The tool preserves the configured floors in branches missing
either class. `fitted` lists only the floors supported by the training labels.
The configured face profile override stays fixed.

On the held-out scenes, inspect rejected/total counts by label (especially
`sharp_profile`) and sample counts by measurement source. The budget governs
training and does not guarantee a held-out rate. These counts describe the
sharpness gate alone. The report writes to stdout and leaves the YAML intact.

## Reviewing RF instances

With the existing local masked KIM retry enabled, a rejected primary may try an unused instance that covers all positive prompts. With a peer, require a strong disjoint peer and global query IDs. Revalidate the alternative. Unknown prompts require independent evidence. Local retries preserve previously exclusive head and torso points when available.

`python -m benchmarks.recognition_mask_gates DIRECTORY` consumes local JSON, without weights. Supply seg_l and seg_xx arrays of {f, m} with proposal id, s and point (two booleans for independently annotated targets). Supply obs_base rows with key (frame followed by A or B), found, mask, maskstatus, maskreason. Only mask=target counts as isolated.

The test trial changes detector proposals. The secondary trial evaluates the lower reserve floor. The larger trial evaluates a different segmenter. Optional obs_{trial} and replay_15_{trial} JSON carry validation and final accepted, anchors, tp, fp respectively (use replay_15_trial for test). Missing downstream results are null. Raw point hits never authorize a retry or a production mask. Report any label-based selection of trial frames as a diagnostic bound.

### Crowded VTT frames

When the detector count alone exceeds `rf_max_instances`, ordinary pose inference and deduplication still run first. With `rf_mask_first`, `rf_local_retry`, `rf_soft_masks` and `mode: all`, a surviving box with no reliable head or torso point can request an isolated pose. This costs one segmentation reservation per eligible frame and one retry per attempted pose. Both use the shared cue and scene budgets. The proposal pool stays capped. A pixel-limit bypass never enters this path.

Require distinct strong assignments for overlapping boxes. Hide all shared pixels and require fresh head, shoulder and hip evidence on exclusive foreground within the original box. A conflicting core vetoes recovery. Discard unsupported extremities. The usual mask validation, KIM and identity gates still run. Inspect records `rf_mask_first_bypass.pose_retry` as `recovered` or `unsupported`. A recovered pose indicates a measurement, not an accepted identity.

### Copied contact poses

With `rf_mask_first`, `rf_soft_masks`, `rf_local_retry` and `mode: all`,
the first pose pass compares corresponding COCO joints in overlapping boxes.
Three coincident core points including a shoulder or hip, a copied chain, or
two distal joints corroborated by the same exclusive RF mask warrant a paired
check. A single touching hand is insufficient. The comparison also runs for
two independently assigned masks. Sharing more than 15% of the smaller mask
still prevents independent-mask protection during deduplication.

Before rotations, the estimator can spend two shared jobs to measure separate
views. Each view excludes every other assigned foreground. A candidate needs
`rf_min_joints`, head support, both shoulders and a hip inside the detector
box on exclusive foreground. The original pose can stay if it already satisfies
these checks without losing a measured joint. Pair selection requires different
heads, rejects copied chains and prefers agreement with uniquely associated
faces. Only a verified pair can replace the original estimates.

With reranking enabled, the two selected queries stay reserved together.
Negative Mask can further subtract pixels from the exclusive mask. Validation,
fallback to the original exclusive candidate and replay all preserve the same
`rf_exclusive_peers` before applying any negative cut. Other queries still
use the ordinary ranking policy. Replay requires the complete peer list and
the original query space.

For remaining conflicts, `pose.deduplication.box_context_retry` and
`partial_pose_recovery` can reserve up to two jobs before rotations. The
cue and scene ceilings stay unchanged. With partial recovery enabled, the
surviving poses undergo a separate check before mask prompts and after a
masked second pass. Exclusive RF support can protect the owner. If configured,
`rf_contact_rtmo` can supply one shared RGB view to arbitrate an ambiguous
limb when both people have independent core landmarks. RTMO coordinates
and confidences never replace the primary estimator's measurements.

If the owner remains unclear, the pipeline removes disputed joints on both
sides. A body without sufficient remaining independent support is ineligible
for SapiensID with `person_pose_ownership_conflict`. Independent face
observations remain available. Inspect draws rejected locations as red crosses.
Tune Detection shows the joint names and retry outcome. The fragmentation
export under `rf_quality.pose_ownership` includes COCO indices, corresponding
distances in source pixels, own and peer mask support, retry decisions and
withheld indices. Source coordinates remain local to the inspection record.

Recollect affected VTT cues to use these decisions. Historical measurements
can still serve as rivals. Cached raw model outputs remain reusable.

When the isolated retry excluded another RF query, the recovered pose must be validated against the same exclusive foreground. The original owner keeps its ordinary mask. The recovered record carries `rf_overflow_peers` for replay. If an excluded instance cannot be retrieved, fail closed. No more permissive identity threshold applies.

### Off-mask shoulder

Under the exclusive foreground policy, a single measured shoulder outside the assigned mask and all matched peers can trigger one budgeted pose retry. The elbow, both hips and at least `rf_min_joints` original points must already be on exclusive pixels. Require all of them again within the configured limb tolerance and a new measured shoulder on the person. Replace only that joint and its confidence metadata. The normal shoulder and whole-mask gates still apply. Inspect and the quality report record `remeasured_shoulder` by COCO index.

### Retained pixel pairs in a longer provisional group

A unique independently measured pair may still qualify for scene-only `mask_pixel_pair` support when another separated observation with a rejected face joins the same provisional owner. The extra rows must be unclaimed, independent and free of ownership conflicts. They supply no votes. Ambiguous pairs, repeated evidence, conflicting claims and multiple scans remain ineligible. Only the two measured witness IDs are promoted. No extra face or body becomes a global reference.

### One unassigned silhouette in a multi-person frame

With mask-first, all-person, soft local retries and mask-only refinement, there can be one unused RF instance after every original detection was assigned. Only consider this path within both limits and outside alternative contact, keypoint, temporal and reranking workflows. Require the expanded assignment to preserve every original owner. Remove peer pixels, remeasure the remaining majority and require a supported head and torso or upper body. Keep ordinary duplicate checks, mask validation and quality gates. Preserve detector scores and label the additional score as segmentation confidence. The extra view is query-only, with the existing `contact_pose_recovered` restriction. Inspect and the quality report include `unassigned_query`. There is at most one extra pose job per eligible cue and no additional segmentation forward.

When the instance-count retry and the ordinary decoder need the same RF forward,
they can share one complete CPU result within that window. This retains query
IDs outside the capped retry pool. The window splits the refinement queue
allowance equally across images and caps each share at 32 MiB for these
planes (including up to 16 MiB of soft masks). A different encoder,
changed pixels or an oversized result falls back to fresh inference.

A provisional back view with a full torso can be corroborated by a different
cue which failed the anchor keypoint rules. Each view needs separately measured
ears, both shoulders, hip support, an independent pixel digest and a disjoint
high-confidence mask. Both must lack a face and show no contact warnings.
The existing two-mask score, margin, size and time gates apply. Both cues
must include a competing subject. Another plausible owner, repeated pixels,
multiple proposals or a reserved slot veto the pair. This uses no predicted
motion or position. Inspect and reports keep the original decisions under
`previous_attempts` and record `mask_pair_evidence` with `rear_witness`.
Both members are scene-only auxiliary observations, ineligible as global anchors.

For an additional RF silhouette in adaptive or targeted rotation mode, a
single tilted face can direct one further pose measurement within the cue's
retry allowance. The original nose and both eyes must already lie inside
that face on exclusive foreground, with none meeting the alignment tolerance.
The eye line must be closer to vertical than horizontal and the five face
landmarks must lie on exclusive pixels. The replacement needs all three
fresh pose points to agree with their respective landmarks under the original
tolerance. Body joints are unchanged. The face supplies a rotation angle
only. A second view cannot add an identity vote or create a reference.
Inspect and the fragmentation export record the signed angle in
`remeasured_head_roll`.

When two provisional body banks each have only a small single witness and
no face comparison, a measured shoulder or hip in a rival mask on a crowded
side requires the same reciprocal separation as two crowded views. The
existing strong-match escape and `weak_singleton_pair` reason remain in
effect. An isolated wrist, an unmeasured limb or crowding alone on just
one side does not activate this extension.

Short-scene reconciliation keeps up to 32 recent scans outside the
explicit selection, within the same 64 positions. For example, an import
of 26 new scans can still check 32 earlier scans. For larger selections
the recent window of 32 including selected scans must fit alongside the
entire selection. Otherwise only that recent window is used. Status,
current-head and policy checks still apply after selecting candidates.
Unselected scans remain read-only under `selected`.
This limits supplementary pair and triplet searches, never the number of
people in a scene. Retained label protection uses the same upper bound.

When measuring an extra contact body removes the only clean anchor of a
short cut, foreground reconciliation may recheck the complete anonymous
group. It needs one crowded view, an unassigned query-only recovered peer
with disjoint stored pixels and at least two independent clean views,
including the configured clean-support count. Each view needs separate
head and torso evidence. All body comparisons must clear cohesion and
double the usual rival margin. Every direct contact comparison and the
mean must clear the match floor plus margin. A reset clock, missing mask,
peer torso dispute, frozen scan or usable face prevents this fallback.
Only selected provisional rows can participate. The ordinary
`mask_fragment_return` proof records the clean count, witness IDs, scores
and excluded peer. Assignments are auxiliary and cannot train a bank.

### Competing composite proposals

With RF mask-first, soft masks, all-person mode and the standard local retry
path, two unassigned boxes may have three candidate masks. The weakest can
duplicate one stronger mask and also cover part of the other. The initial
full-frame assignment gets one additional comparison without this query
if the two better masks satisfy the usual 15% overlap limit, the weaker
query overlaps both above that limit and at least 85% of both its own
area and one stronger mask coincide. This uses the same overlap tolerance
in both directions. Equal scores at the cutoff keep the ambiguity.

The new assignment must be complete, meet the configured global margin,
preserve every existing match and separate all masks. The proposal pool
and query IDs remain intact. Inspect and the diagnostic export record
`composite_query` for the newly matched boxes. The ordinary pose, mask,
quality and identity checks still apply. The collection contract changes
only where this retry is active. No extra detector or segmenter is loaded.

## A hand across another person's leg

With mask-first RF, soft ownership, prompt recovery, local retry and
adaptive or targeted pose rotation, one disputed shoulder can trigger one
additional segmentation of the padded pair. This is limited to two boxes
and two matched proposals in mask-only mode. The forearm must cross from its
own mask onto the peer near a measured knee and ankle. The wrist must be in
the detector box and pass presence, visibility and flip checks. Its score
is never raised. Proximity is measured relative to the mean of the forearm
and shin lengths in this cue.

The local crop follows the sideways pose angle already chosen for the arm.
No full-frame search or extra pose pass is made. The retry consumes a job
from the shared budget. Both local instances must improve their RF scores,
pass the global assignment margin and retain at least 85% of each outline
in both directions. The disputed endpoints must change sides in the same
connected region. All other trusted joints must retain exclusive support.
The uncertain ankle is excluded, never reassigned. Both masks must pass
ordinary validation together. A failed trial preserves the initial result.

Inspect and the quality report expose the local angle and excluded ankle as
`wrist_crop_angle` and `withheld_ankle`. Replay uses the crop, rotation and
local query IDs together. The updated pose contract prevents direct reuse
of old collection decisions. Historical measurements remain rival evidence.

## Rechecking a missing head on overlapping person boxes

The center of a face can be in two boxes even when only one validated mask
covers it. To retry in this situation, require every competing box at the
center to have a usable mask with no foreground across the face or along the
path to the shoulders. An occupied neck records `peer_mask_contact`.

With only two original body points, require both shoulders and a fresh nose
and both eyes. With one visible shoulder, require three repeated body anchors,
all three head measurements and a neck path consistent with the direction
of the face. Two eyes without a detected nose require both shoulders and
three repeated anchors. A failed visibility check on a high-scoring nose
cannot take that route. Recheck partial and overlapping claims on the
exclusive body points and on the outgoing pose with its peers. A failed
ownership check records `ownership_unconfirmed`. Only measured head joints
move. The original body, face rejection gates and gallery rules remain in
force. These views all belong to one cue.

### Disjoint heads in a crowded cue

A face vetoes a retry only on a mask it touches. If several separate people
are eligible, try the higher confidence face first, then use its position
to break ties. Each measured head belongs to one cue. Reuse an already
admitted rotation under RF local retry even when contact recovery is off.
An extra crop still requires contact recovery and an available job after
contact and limb work. Disabling local retry or rotation disables both paths.

When only the configured RF instance count was exceeded and all boxes fit
the pixel capacity, a validated fallback mask can support a final crop.
Require all three head measurements and the extra same-cue ownership proof.
Report this under `rf_mask_first_bypass.head_retry` so Inspect and the
fragmentation audit can distinguish it from a mask-first rotation.
Neither the proposal limit nor the total retry budget changes.

A single hip with lower confidence in the repeated view can still be
consistent with the original pose. It must remain close inside the mask.
Require both shoulders and two more repeated elbows, wrists or hips, plus
a successful ownership check against all people in the cue. A missing
coordinate, displaced hip, flip-only failure or lost shoulder still vetoes
the retry. Only measured head points may be copied. The original body
remains unchanged.

### Repeated ear measurements

A repeated ear pair must bracket the face detector's eyes in both views,
stay within the paired landmark tolerance, and belong to the same connected
foreground as both shoulders. A competing box at the face centre rules out
this corroboration. It can support two measured eyes on a cropped torso.
For detector scores from 0.85 to below 0.90 require the full measured head,
both ears and another body anchor beyond both shoulders. The face quality
filters still apply.

On a long body, a single measured hip can move farther than the face-based
tolerance while remaining within the existing limb reference radius (8% of
the box diagonal). Require an uninterrupted foreground path shorter than
or equal to one face width or height, whichever is smaller, and a repeated
elbow and wrist on the same side. Require the higher detector floor and a
full head for this case. Keep the original hip. All three paths require a
fresh ownership check against every person in the same frame.

### Independent partial torsos

In a short scene with evidence-based matching enabled, two withheld views
without a usable head can support one scene-local identity. Both need
validated exclusive masks, a measured shoulder, hip and knee with a clear
path on the same side, hip support on both sides, and no competing face
pixels. The masks must represent substantial subjects (at least 5% of the
frame with mask score at least 0.75) with comparable pixel counts. At least
one mask must have been explicitly separated.

Use two independent cues at distinct times. Do not compare movement or
screen position. Apply the existing shoulder support floor of 0.50 and the body
score and bidirectional margin required for independent foreground pairs. Veto a third competing sighting or a potential
match to an already accepted subject. Keep both samples auxiliary with
`mask_pair_evidence`, `partial_torsos` and scene-only reference scope.
No recovered torso becomes a global gallery anchor. Missing masks, reduced
memory budgets or stricter minimum support keep the original decisions.

## Small profiles visible in two thumbnails

A provisional body core can retain a second view that failed its keypoint
rule. Each foreground must contain at least 80% of one face box rejected
for size alone. In each saved mask, a visible ear must connect to both the
centre of that box and the shoulder on the same side. Check every pixel
along each segment, including the endpoints. A competing face centre
inside either foreground disqualifies the pair even with low box overlap. The core also needs both
shoulders. The other crop must be separated from neighbouring masks. The
face remains rejected and contributes no identity vector.

This path requires two independent cues at most three seconds apart, the
same shot, comparable mask areas (ratio at most 1.25), body similarity at
least 0.70 and at least 0.20 above the configured body floor. Every other
body must trail by at least 0.20 or twice the ambiguity margin, whichever
is higher. These conservative checks limit confusion with similar clothes
when the second crop has too few visible points. No position is extrapolated.
At a scan boundary, ordered original clocks and compatible thumbnail
signatures are required in place of a shared shot ID. Reset clocks do
not qualify. Existing support requirements above two disable this path.

Inspect and reports retain the preceding decisions. The new proof uses
`profile_pixels` inside `mask_pair_evidence` or `mask_pixel_return`. Both
sightings remain scene-scoped auxiliary evidence. A missing bitmap or
insufficient decoding budget leaves the original decisions unchanged.

## Two independently cropped views with one visible shoulder

Two unassigned bodies that lack an eligible core can support a local
identity when each crop shows just one visible ear and shoulder on the
same side. One crop has no supported nose or eye and no face centre in
its foreground. The other requires a single unclaimed face box rejected
for visibility, with at least 80% of its area and all three original
nose and eye points inside the foreground. Verify every pixel along the
segments to the ear. Veto a second visible ear or a competing face centre
inside either mask. Keep the face rejected.

The two measurements must come from distinct shots and independent
pixels in one scan. Do not extrapolate motion. Require validated masks
covering at least 5% of the frame with a score of at least 0.8, no
overlapping masks and at most 10% unverified box overlap. Disallow
a rear crop covering a quarter of any face box. With sparse torso
evidence, require body similarity of at least 0.60 and the configured
floor plus the larger of 0.10 and twice the ambiguity margin (minimum
margin 0.03). Use this larger gap for every simultaneous alternative and
every competitor matching both views. A closer individual match within
the ambiguity margin also disqualifies the pair. Any competing plan
leaves the previous decisions unchanged.

Inspect and reports retain both original decisions. The new
`mask_pair_evidence` proof records `side_pixels`, the two witness IDs,
the direct score and both margins. Only these two views receive a local
auxiliary assignment. No gallery reference or face vote is added.

## A contact pair with a second head

When the contact reviewer reports an additional head in a measured
foreground, check that the mask contains the centres and at least half
of two disjoint face rectangles, including the linked detection. A
duplicate overlapping face box does not establish a second person.

Withdraw a tentative pair only if both members are provisional
auxiliaries with no clean support and the policy requires at least
two clean witnesses. Inspect and reports show `mask_unexplained_head`
for the contaminated crop and `contact_witness_withdrawn` with the
original witness ID for the dependent view. The body measurements
remain available. Neither face assignments nor an independently
supported, accepted or protected group can be changed by this check.

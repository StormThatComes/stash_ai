## Reviewing RF instances

With the existing local masked KIM retry enabled, a rejected primary may try an unused instance that covers all positive prompts. With a peer, require a strong disjoint peer and global query IDs. Revalidate the alternative. Unknown prompts require independent evidence. Local retries preserve previously exclusive head and torso points when available.

`python -m benchmarks.recognition_mask_gates DIRECTORY` consumes local JSON, without weights. Supply seg_l and seg_xx arrays of {f, m} with proposal id, s and point (two booleans for independently annotated targets). Supply obs_base rows with key (frame followed by A or B), found, mask, maskstatus, maskreason. Only mask=target counts as isolated.

The test trial changes detector proposals. The secondary trial evaluates the lower reserve floor. The larger trial evaluates a different segmenter. Optional obs_{trial} and replay_15_{trial} JSON carry validation and final accepted, anchors, tp, fp respectively (use replay_15_trial for test). Missing downstream results are null. Raw point hits never authorize a retry or a production mask. Report any label-based selection of trial frames as a diagnostic bound.

### Crowded VTT frames

When the detector count alone exceeds `rf_max_instances`, ordinary pose inference and deduplication still run first. With `rf_mask_first`, `rf_local_retry`, `rf_soft_masks` and `mode: all`, a surviving box with no reliable head or torso point can request an isolated pose. This costs one segmentation reservation per eligible frame and one retry per attempted pose. Both use the shared cue and scene budgets. The proposal pool stays capped. A pixel-limit bypass never enters this path.

Require distinct strong assignments for overlapping boxes. Hide all shared pixels and require fresh head, shoulder and hip evidence on exclusive foreground within the original box. A conflicting core vetoes recovery. Discard unsupported extremities. The usual mask validation, KIM and identity gates still run. Inspect records `rf_mask_first_bypass.pose_retry` as `recovered` or `unsupported`. A recovered pose indicates a measurement, not an accepted identity.

### Copied contact poses

An overlap over 15% still excludes the pair from independent-mask protection during deduplication. Under the local soft-mask policy above, a unique pair of globally assigned but overlapping instances can be remeasured if three measured head or torso points coincide. Require a strong instance and an exclusive majority satisfying `rf_min_coverage` on both sides. Do not mix local query spaces or combine this path with reranking or negative correction. Reserve two pose jobs together. Each person must independently show head support, both shoulders and a hip. On failure keep both original poses and assignments. On success `rf_pose.contact_split=exclusive_pose` records the source. Normal mask validation and identity decisions still apply.

For the same full-frame query, validation and backfill exclude every shared pixel used as background during pose measurement. A high soft probability cannot restore those pixels. The selected candidate stores its RF peer IDs in `rf_exclusive_peers`. Inspect and the fragmentation report show the peer count. Replay requires the complete peer list and the same query space. Earlier pose-only records keep their original soft-mask replay and are historical rivals only. Recollect the VTT cues to use the new mask contract.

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

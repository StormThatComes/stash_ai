# Recognition review tools

## Inspect Unassigned

Limit the search by numeric scene ID or minimum recorded sharpness. Choose
motion, defocus or aggregate blur to find measurements above that active Kim
cap. Enter a maximum absolute excess such as 0.02 to study near misses. A
disabled cap never counts as a failure. The separate missing category covers
incomplete and unavailable measurements. Rows without a second Kim failure
come first, followed by increasing excess, decreasing sharpness and stable
scene, cue, kind and observation identifiers. Other quality rules can also
block admission.

### Body evidence in VTT

Expand **Body → person_insufficient_evidence** in Inspect Scene or choose
that state in Inspect Unassigned. The first recorded size or pose issue
in the following order determines the subgroup.

| Subgroup | Retained evidence |
| --- | --- |
| `no_pose_evidence` | The keypoint check failed and the usable count was zero. |
| `insufficient_keypoints` | The keypoint check failed with a positive or unknown count. |
| `insufficient_pixels` | The crop failed the size check. |

When Kim reports a missing mask, Inspect checks the recorded collection
failures. Size or pose issues take priority, followed by overlap and
ambiguous face association. A missing mask alone appears as
`person_mask_unavailable`. Older records without enough information,
unrecognized conflicts and model errors keep their original reason.
Details retain the original rejection and individual checks. When a
required Kim measurement is missing, it fails once and the enabled
numeric limits show `not_evaluated`. Disabled limits stay disabled.

Use **Body evidence** in either search to include secondary issues. For
example, a small crop with zero usable joints appears in one subgroup and
matches both filters. Inspect Scene also searches assigned observations.
For unlinked bodies with at least two in-crop COCO17 points, a single arm
or leg yields `single_limb_only`. Head-only points or points entirely
outside the head and torso across multiple limbs yield
`insufficient_anatomical_coverage`. These flags describe detected points.
They cannot establish what else was visible in the frame. They leave all
collection decisions and memberships unchanged.

For new final recovery decisions with insufficient evidence, Details shows
independent query votes against the required minimum and up to eight duplicate
examples. Check the timestamp and retained pixel reasons on the linked
observations. Historical decisions without this evidence remain unknown.
The diagnostics do not promote attachments or change the reference bank.

## Compare labelled multi-person cues

```powershell
python stash_ai.py recognition tune-detection --face-config A.yml --compare-config B.yml --labelled-cues pairs.json --comparison-dir ab
```

Choose a new private output directory. The report contains original imagery.
Provide a JSON list of up to 1000 distinct scene and zero-based cue combinations.
Annotate each visible subject as a face and body pair. Use pixel coordinates
within the VTT cue in left, top, right, bottom order. Optional mask samples give
x, y and the expected foreground value.

```json
[
  {"scene":"42","cue":1,"pairs":[
    {"face":[10,20,45,64],"body":[4,12,120,180],"mask":[[31,61,true],[5,175,false]]},
    {"face":[130,30,162,70],"body":[108,20,210,175]}
  ]}
]
```

Both configurations process the same unannotated crop. Use index.html to
open the A and B panels. In comparison.json, unresolved_to_correct counts
recovered pairs and correct_to_swapped counts assignments to another
labelled person. Wrong assignments to an unlabelled detection are separate.
Matching requires a unique best intersection over union of at least 0.5
for each box. Ties and collisions remain unresolved. The mask results report
availability, area, and the number of matching labelled points. Point samples
do not measure whole-mask intersection over union.

## Solver Builder and goal-first scheduling

Use the settings window for goal policy, physical pairs, performer tracks,
holdout validation and outside-change limits. Enter repeated pairs or tracks
as space-separated tokens, for example `f1:b1 f2:b2`. Drafts preserve these
settings in the generated report-merge command.

The optional solver execution profile supports the following settings.

```yaml
execution:
  solver:
    initial_scenes: 4
    maximum_scenes: 8
    defer_window: 4
```

With `--solver-goal-first`, local panels only influence proposal order. A full
trial must still confirm a solution. Changing the limits requires a new journal.
For a smoke test with the face fixture from benchmark_merge_solver, 20 total
scenes including empty padding, eight trials and no feasibility or targeted
trials, both 4/8/4 and 2/6/2 selected scenes 1 and 2. First full solutions
arrived on trial 1 after 1.18 s and 0.65 s respectively. This single sequential
comparison includes warm-up effects. Keep the defaults and measure repeated
time to first full solution on representative goals before tuning.

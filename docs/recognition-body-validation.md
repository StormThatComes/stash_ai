# Validating body decisions on held-out scenes

Use independent body labels with `recognition evaluate --labels labels.json --all-scenes`. Label values must be globally consistent for any person appearing across scenes. These options work in local replay only.

* `--stable-body-order` sorts the body-first seed pass by cue and detector geometry and tests competing pairings. Same-cue copies with identical retained evidence abstain. Storage, live recognition and the thresholds stay unchanged. Compare entire partitions before enabling changes in live matching.
* `--gallery-audit` freezes eligible labels in the first two occupied cues. It compares subsequent queries against that bank, then removes the true owner and reruns the margin check. Weak anatomy is query-only. Source-size bands include rejected rows. Missing vectors cannot be scored. The optional fusion probe requires face coverage across every competing owner. Its equal weights and body threshold are experimental. A closed/open outcome of correct/wrong is a false acceptance when the person is absent. Empty means no available competitor. Independent witness counts use the same pixel and appearance rules as local identity matching.
* `--body-holdout 0` does extra cold replays for each labelled scene and each threshold. The argument is a nonnegative training false-pair allowance. Nine grid values plus the YAML baseline are deduplicated. For every held film, remove its results and all films sharing a truth identity before choosing. Folds without a compliant training candidate with any true pairs are unscored. Compare held_out to baseline_same_folds. search_only includes all scenes and must never serve as validation. This is a local pairing test and excludes cross-film merges.

For the visibility comparison, recollect the same frames independently in two databases with PMPose score 0.45, presence 0, and visibility 0 versus 0.50. Keep masks, faces and other settings fixed. Run `python -m benchmarks.recognition_body_order a.yml a.json b.yml b.json --permutations 24` from the repository root. Profiles and ID sources 0 and 1 are crossed in both orders. Higher ID source numbers are repeatable random controls. The benchmark checks common detector boxes, uses only scratch databases for renumbering and emits partition digests without embeddings. Use scene-specific label files with --scene. Different boxes or duplicate boxes stop the comparison.

## Automatic foreground decisions

`recognition run` resolves supported masks while building identities. No labels,
review queue or saved solver plan is required. In the shipped version 2 YAML,
`matching.body.identities` enables `defer_contact_births`, `tracklet_matching`
and `body_first_matching` with `scene_bonus_mode: evidence`. The mask checks
use `pose.mask.apply_to.contact_confirmation`. Keep `storage.retain_body_masks`
enabled for the checks that measure face and silhouette coverage on retained
bitmaps. Missing bitmaps cannot supply that evidence.

* A partial body can support a local decision when independent views agree,
  the pose supports ownership and competing people lose by a sufficient margin.
  A disputed mask may be left out even when its neighbours identify the person.
* Locally recovered views use the auxiliary role with scene scope. They cannot
  propagate a new body reference through the rest of the library. Inspect shows
  the decision reason, supporting observations and the earlier attempt.
* With global matching enabled, eligible provisional groups can query other
  scenes. The global planner checks original witnesses, competing identities,
  face contradictions, independent evidence and co-presence. An unconfirmed
  query can stay provisional. A weak isolated crop may be withheld entirely.

For a labelled validation run, read `physical.performers.clean_scene_people`
alongside `scene_people` and `missed_scene_people`. A clean person has one
uncontested accepted ID in that scene. Check `with_provisional` for splits
between an accepted ID and a pending one. Check false merges alongside splits.
For returning performers, compare `consistent_recurring_people` with
`recurring_people` using labels shared across independent videos. Splitting
one clip into two scenes tests scene boundaries only.

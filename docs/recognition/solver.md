# Merge goals and solver search

[Documentation index](../README.md) · [Recognition workflow](../facial-recognition.md)

- [Split a performer containing different people](#split-a-performer-containing-different-people)
- [Find a feasible merge, then tighten it](#find-a-feasible-merge-then-tighten-it)
- [Targeted merge trials](#targeted-merge-trials)

`report-merge --solve` searches one shared configuration for one or more explicit
sets of Stash performer IDs. Members of each set are intended to be one person;
different sets must remain separate. These are evaluation constraints, never
forced assignments inside recognition.

```powershell
python stash_ai.py recognition report-merge --performer-set 123,456,789 --performer-set 234,567 --solve --max-trials 500 --yaml-output merged.yml --output merge-goals.json
```

Use the same input YAML for scanning and solving. `--face-config input.yml`
selects the input configuration; omitting it loads `facial_recognition.yml` from
the current directory (or built-in defaults if absent). `--yaml-output merged.yml`
only names the result file and never selects an input configuration. Incompatible
input diagnostics include the resolved configuration and database paths.

The solver searches minimum support counts in **2..8** for recognition, clustering
and enabled SapiensID routes, including `min_identity_support`, `min_merge_support`,
`min_support` and `attach_min_support`. Global body matching also respects
`max_references` when it is smaller than 8, and requires at least 2 references.
Input counts outside this range are adjusted starting with the baseline replay;
the trial report and exported YAML diff include the adjustment. Newly enabled
routes use the same bounds. These limits apply with or without `--no-strict`
and only affect solver search; ordinary recognition retains its configured counts.

The solver keeps `matching.body.anchors.keypoint_rules` exactly as configured
during numeric tuning, including custom point lists and empty rules. To also
compare the two predefined whole-rule alternatives on the winning numeric
configuration, add `--compare-anchor-rules`. These replays share the existing
`--max-trials` budget. [Regional anchor rule profiles](../sapiensid-hybrid.md#regional-body-anchor-keypoints)

Configuration examples use YAML v2. Diagnostic field names may use the internal
v1 paths (for example, `sapiensid.identities.anchor_keypoint_rules`); exported
winner YAML and diffs follow the input file's layout.

See [solver report interpretation](solver-report.md) for JSON fields and blockers,
[parallel execution](solver-parallel.md) for CPU/RAM controls and
[feasibility and checkpoints](solver-feasibility.md) for recovery.

## Build a command from portraits

Launch the desktop builder from the repository directory with the same recognition YAML and faces database used for the scans.

```powershell
python stash_ai.py recognition solver-builder --face-config facial_recognition.yml
```

Use `--faces-db` to select another database and `--scope` when it contains more than one Stash scope. The gallery reads retained portraits and crops a page at a time. Filter by performer ID or scene, select portraits across pages, and choose **New merge group**. Each group becomes one `--performer-set`. To move selected performers into another group, select that group in the plan and use **Move to group**.

The gallery lists performers with at least one current solver sample in the active scope and scene filter. A tile can have samples even if no thumbnail was retained. A check mark and the group name (for example **✓ Merge 1** or **✓ Split**) show goals already in the plan. Selecting an assigned portrait marks its row with an arrow in the plan on the right. Adding or moving performers scrolls the first affected member into view.

Enable **Group by scene** to browse the left gallery one scene at a time. Select a scene to see its performers, then open a portrait to see that performer's samples in the selected scene. Selections carry across scenes. Turning grouping off returns to the flat gallery.

In **Scenes · in sets**, a row such as **32 · 3/5** means that three of the five distinct performers with current samples in scene 32 belong to a `--performer-set`. The count updates as you edit groups and covers the whole scene even when you filter by performer or open a portrait. A split goal alone does not count as a set. The **✓** marker still indicates a manual **Complete cast** declaration.

Select or open one portrait and choose **Exclude performer from scene…**. Accept the scene ID from the gallery or enter another ID. The builder creates a single-performer set when needed. If the performer already belongs to a merge group, the dialog names the whole group that will be excluded. You can also select a group in the plan and choose **Exclude group from scene…**.

Each excluded scene appears under its group and adds one `--exclude-performer-scene` flag. For example, excluding group `900,901` from scene `3` produces `--performer-set 900,901 --exclude-performer-scene 900:3`. The scene stays in the replay for other performers. The group needs positive evidence in another scene. To undo an exclusion, select its **Excluded from scene** row and click **Remove selected item**.

To tell the solver that the current cast of a scene is complete, tick **Complete cast** for that scene or use **Complete cast scenes…** in the plan to enter IDs and inclusive ranges such as `32,51-55,65`. Assigning all performers to sets does not automatically declare a cast complete. The builder keeps the declaration in the draft and exports it as `--complete-cast-scenes` alongside your merge or split goals. Copying validates the declared scenes against the current compatible scans, including complete scans with an empty cast. [Complete cast evaluation](solver-report.md)

Choose **Split performer** for a mixed identity. Double-click its portrait to browse samples in scene and cue order. Select one sample per different person and click **Add split examples**, or leave the split without examples. A face and its linked, accepted body are one sample. Double-click a sample to enlarge its retained image. See the [split criteria](#split-a-performer-containing-different-people) below.

Enable **Show body masks** above the samples to highlight the selected person's retained mask in green on thumbnails and enlarged previews. For a face with an accepted body belonging to the same performer, the gallery prefers the masked body crop. If only the face crop is available, it shows the portion of the mask that overlaps that crop. **No mask** means the gallery could not display a stored mask for that image. Toggling masks keeps the current page, scene and sample selections.

**Solver builder…** in Inspect Scene and Inspect Performer transfers the selected performers and observations. To label an observation, select its destination merge group and choose **Include in group** or **Exclude from group**. A single-performer group can hold these labels. **Add pair to solver** in Compare performers creates a merge group for the displayed pair. Related inspector windows share the editor for their database, YAML and scope.

Double-click an **Include** or **Exclude** row in the plan to open the observation's current performer and select its tile on the correct page. This also works when the performer belongs to a different group or the tile combines a face and body. If the builder cannot identify a unique current performer, it keeps your view open and displays a message.

**Settings…** controls the trial and resource budgets, goal-first screening, checkpoint/resume, report path and full or diff YAML export. **Save draft…** stores the editable goals and settings in a JSON file for the current catalogue. You can save a split while still picking its examples. **Copy command** checks the goals against retained evidence and copies the command for PowerShell or Bash. Run it from the repository directory when ready.

When you reopen a draft after a rescan, the builder can move an **Include** or **Exclude** label to a new ID only if the sample and any linked counterpart have a unique, exact pixel match in the same scene and cue. If pixels are missing or duplicated, the builder checks the original IDs and their link within the saved scan. For example, an accepted body may have a linked face that failed quality checks and has no retained crop.

Older drafts may lack fingerprints for those samples. Reopen the draft while the original scan is current and save it again to record the links. If a label still needs review, the builder keeps the original ID and marks each affected row in red with an exclamation mark. Check those observations before copying the command.

Choose **Export fragmentation…** to review your merge groups against retained run decisions before running the solver. The [offline ZIP](reports.md#review-builder-groups-against-recognition-runs) includes the current plan, even if you have unsaved edits. Open `vtt.html` after extraction to see [VTT diagrams](reports.md#vtt-diagrams) without source frames. Clear **VTT diagrams** to omit the HTML viewer. Choose [Standard, Extended or Replay](builder-export.md) and optionally compare a previous ZIP. Keep Replay private because it contains biometric vectors. With no merge or split goals the button reads **Export latest run…** and exports the last retained rebuild without labels.

## Split a performer containing different people

Use `--split-performer` when an existing Stash performer groups observations
of different people. The goal succeeds when the performer has **zero accepted
observations anywhere in the replay**, and each of their original observations
is withheld or assigned to another existing Stash performer. One recipient is
enough. Withholding every observation also satisfies the goal. The solver
prefers fewer unassigned observations across the replay when other goals and
collateral impact are equal. The report evaluates a read-only replay of the
selected training scans.

```powershell
python stash_ai.py recognition report-merge --split-performer 900 --solve --output split.json --yaml-output split.yml
```

If you know two samples show different people, copy their observation IDs from
Inspect Scene or Inspect Performer and pass `--split-performer 900:obs-a,obs-b`.
Each ID represents a different person. Examples have the same assignment weight
as every other observation. Once the source performer is gone, these outcomes
are possible for the two examples.

| First example | Second example | Result if the other samples meet the goal |
| --- | --- | --- |
| Existing performer A | Existing performer B | Satisfied |
| Existing performer A | Withheld | Satisfied |
| Withheld | Withheld | Satisfied |
| Existing performer A | Existing performer A | Unmet |

A linked face and body form one physical sample. Either assigned observation
identifies its owner for the example comparison. Conflicting assignments within
a sample and observations missing from the replay leave the goal unmet.

The solver freezes eligible recipient identities from the snapshot's active
Stash performer bindings in the same scope and model namespace. A newly
created identity, an unpublished identity, a retired alias, or another
performer marked for dissolution is ineligible. Repeat `--split-performer`
to dissolve several performers in the same replay. Add `--performer-set` to
also consolidate fragments. Existing members of a recipient and observations
restored to their original performer are exempt from the split's new-outsider
count. Other outside observations newly attached to a recipient count toward
the configured limit. Strict merge goals retain their own coverage
requirements. Split goals allow withheld observations under every goal policy.

The summary reports the source's remaining observations, fully assigned samples
and existing recipient count. The JSON `performer_splits` rows map recipient
identity IDs to Stash performer IDs and show each named observation's owner.

## Find a feasible merge, then tighten it

The first fully solved replay (including an already solved baseline) starts a
dedicated `tightening` phase. Remaining ordinary search slots strengthen the
solution instead of treating unchanged fragmentation as stagnation. The best
completed configuration is still saved immediately; interruption or a failed
probe cannot replace it with an unverified boundary.

Among fully solved configurations the ranking first minimizes established outsiders
attached to the goal sets, then outside assignment losses, split pairs and newly
joined pairs, in that order. At equal collateral impact it prefers fewer extra
goal fragments, then **fewer unassigned observations across the whole replay
selection**, including observations outside the requested sets. At equal coverage
it prefers restoring relaxed admission requirements,
preserving face support of frozen face references, stronger face-core matching, face views/attachments, the hybrid face floor, and
body matching, in that order. Within each tier, bounded normalized strengths are
summed (integer support uses `value / (value + baseline_scale)`). Switching more
frozen face references to body-assisted matching than in the first feasible
solution incurs a penalty before threshold strength; simply dropping auxiliary
observations earns no route-preference reward. Original goal
quality, local stability and smaller YAML changes break remaining ties. Thus a
loose input YAML does not win merely because it needs fewer edits. All positive
sets, negative scene/observation constraints and explicit outside limits still
have to pass the full production rebuild.

Coverage counts each retained face/body observation address once, on a fixed
population of compatible selected scans. A face and a body are separate evidence
observations; this is not a count of physical people. Rejected or unavailable
rows cannot improve the score by disappearing from the denominator. Production
matching still decides every assignment. Existing set goals, exclusions and
explicit outside limits take precedence; among unsolved trials their original
goal quality and collateral ranking still precede coverage.

Recovering a previously unassigned observation into a target set does not incur
the automatic established-outsider penalty. That penalty still protects rows
assigned in the baseline replay, and `--max-new-outsider-observations` still
counts **all** new target attachments, including recoveries. Outside assignment
losses, splits and joins retain their priority over coverage. At equal collateral
impact a stricter solved configuration cannot win by leaving more rows unassigned.

Full and compact JSON expose `goal_result.assignment_coverage` per trial and
`best_result.assignment_coverage` for the winner: `total`, `assigned`, `unassigned`,
`gained`, `lost` (relative to baseline replay), and `recovered_target_attachments`
(target-set links exempted from the automatic outsider penalty). Console summaries
show the same global counts separately from set-only `assigned` counters. Coverage
is a ranking preference, not a requirement for zero unassigned observations or an
accuracy estimate; the solver still selects only among completed production replays.

The first feasible replay's accepted production routes determine which matching
gates receive a strength reward. Unused changed gates are restored towards the
input policy rather than driven to an arbitrary domain extreme. Admission gates
(anchor/auxiliary quality, pose and body keypoint rules) are also restored only
up to their input requirements: filtering out additional evidence is not rewarded
as stronger matching. Booleans and null opt-outs are not scalar tightening axes.
The active scope is frozen for comparable trial rankings and included in
`search.tightening.matching_parameters`.

Tightening tries measured values and brackets a passing setting with an observed
failing setting, down to integer or six-decimal resolution. A bracket is reused
only with identical other parameters; clustering is not assumed globally
monotone. Joint probes cover cohesion/match dependencies, effective face/view
thresholds, hybrid gates and learned blocker groups. Every proposed point must
pass replay; no interpolated configuration is exported. Parallel trials drain
pending results when those results are needed for the next boundary proposal.
`tightening_frontier_exhausted` means the current local proposals were exhausted,
not that a global optimum has been proved. The total trial ceiling and the
reserved ablation/robustness budget still apply.

Targeted planning gives measured face routes priority while preserving slots for
hybrid and body fallbacks. After two consecutive preferred face proposals for a
set, an available fallback gets a turn. A face proposal that reduces the current
ambiguity margin, or goes below the configured hybrid face floor when SapiensID
is enabled, is marked `uncertain_face` and follows available hybrid proposals.
This does not compare face and body cosine scores directly or modify production
matching: face evidence still wins first where its guards pass; body evidence
can resolve ambiguity or missing faces. Anchor references, direct auxiliary
attachments and supported views retain their production authority rules.

`search.tightening` and the final console summary report the first feasible
trial, completed tightening replays and parameter scope. These are local
experiments on retained evidence, not a false-merge guarantee for future samples.

Search measures strict representative similarities, explores joint thresholds,
margin/support gates and retained role-quality gates, then refreshes candidate
thresholds from rebuilt representatives. Each trial is verified by full replay.
Budgets bound attempted replays, including baseline. Search is heuristic and
non-exhaustive. Neither budget exhaustion nor an unsuccessful search proves
that no possible configuration works. The selected result is the best among
completed trials, not a guarantee of the global optimum. If no changed candidate
beats baseline, the current configuration is explicitly selected as unchanged.

The default budget is **500 attempted replays, including baseline and failed trials**. It is a
ceiling, not a target or an exhaustive Cartesian grid. `--max-trials 1` evaluates
only baseline when the input already satisfies the active policy. A strict repair needs
at least two slots for the input comparison and the repaired baseline. The separate `recognition tune` Cartesian-grid command retains its
own default and limit.

### Strict solver configuration

Solver search defaults to `execution.solver.strict: true` (v1 `execution.solver_strict`).
The adjacent-cue body threshold must be at least 0.02 below the ordinary local body
match threshold when independent body identities are active. A null track threshold
inherits local cohesion. Strict recommendations preserve enabled matching routes and
the retained scan contract. These checks apply to full YAML and diffs. The merge
goal policy is controlled separately.

When the input supports Context View enrichment or cross-scene provisional face
groups, strict search keeps the face scene bonus positive or the local birth
support at two or more, respectively. For a working body scene bonus, the
effective bonus must stay positive and local cohesion must allow a mean below
the ordinary match cutoff. Even a small positive discount qualifies. A null
body bonus inherits the face bonus.

Local support requirements must fit the scan's finite cue limit when that route
was reachable on input. The early View repair and the selected-bank hybrid
fallback each check their own reference capacity. Existing unreachable routes
are reported and search can proceed. A proposal that introduces a new capacity
warning is rejected before replay. Explicit holdout controls can disable a route
to measure its effect.

Equal scan and sample floors are valid. Face ambiguity and co-presence advice
allow search to continue. Portrait selection and weights stay under user control.

When the input needs repair, the solver tries bounded alternatives using the
existing evidence, keeps active input routes and compares the original assignments
against the eligible candidates. The original replay counts toward `--max-trials`
and is available in `simulation.input_control`. The trial named `baseline` is the
first eligible repair. Additional repairs compete on the same recognition objectives.
Static checks run before dispatch and use no replay slots. The input file stays
read-only and exported changes are relative to that file.

The report's `config_policy` records the input findings, repair and rejected rules.
A repair outside the retained evidence contract returns exit code 2 with the
affected YAML paths and suggestions. The same exit code reports a one-trial budget
that cannot compare a repair. A completed search may still have unmet merge goals.

To use the previous unconstrained search for a single run:

```bash
python stash_ai.py recognition report-merge --performer-set 123,456 --solve --no-strict
```

Set `execution.solver.strict: false` to persist that choice for one profile.
Use `--strict` to override that profile for a single invocation.

With `sapiensid.enabled: true`, the search tunes all four matching gates:
`sapiensid.matching.face_floor`, `person_threshold`, `ambiguity_margin`, and
`min_support`. At the production frozen query stage, a read-only observer measures
eligible goal evidence against all reference cores **before face-floor nomination**.
This includes rejected queries of auxiliary-only fallback performers that have no
strict catalogue identity. In strict goal mode all original goal observations are eligible.
It records face/body boundaries, reference and independent query support, missing
features/core guards, and competitor scores. No observer is installed in ordinary
runs, and enabling diagnostics does not change production decisions.

Measured proposals clear multiple blockers together: for example a query can need
a lower face floor, lower body threshold, and lower independent support in the
same replay. Body modes and original query cores are measured independently;
alternative cores are not treated as simultaneous obligations. Quality proposals
use retained pose, visibility, size and sharpness measurements. Missing measurements
and invalid alignment remain explicit; no embeddings or quality values are invented.

Within-set acceptance bounds are compared with between-set/outsider rejection
bounds. The report lists `separation_intervals`: a threshold must be at most the
weakest desired score and strictly above the strongest unwanted score to separate
those frozen witnesses through that gate. Support uses integer boundaries, scores
use six decimal places. Feasible intervals produce joint proposals that preserve
other blocking gates. Overlapping intervals explain why that single scalar gate
cannot separate these witnesses at the search resolution. They **do not prove**
that no shared YAML configuration works: competitors, reference reconstruction,
other routes and combined gates still require full replay.

Independent probes remain available when diagnostics are incomplete. Face/body
thresholds are tested below and above their current value by `.02`, `.05`, `.1`,
`.2`, and `.01`, interleaved with measured boundaries. Margin and support have
separate probes. Coordinates and joint proposals are interleaved, including face
parameters, so a large pair list cannot consume all early probes. Dense measured
boundaries are spread through the search order.

A beam of **three to eight diverse completed configurations** gets adaptive
descendants. Its width follows partition and blocker diversity over the last
16 completed trials; repeated plateaus shrink it, diverse outcomes expand it. The beam keeps the highest-ranked result, prefers different final
partitions, and reserves room for different parameter routes on a plateau. A
repeated inferior configuration does not create another unbounded search branch.
Up to 13 baseline explorations warm up the active families while baseline is
still the best result. An improvement ends the initial baseline-only priority:
the new winner is expanded in the next available normal slot, subject to the
reserved baseline slot. Baseline exploration continues once per four completed
normal trials, and at least every other adaptive parent preference goes to the
current winner when its streams have candidates. Other parents have a separate
rotation. Bidirectional, minimization and robustness trials do not advance these scheduling
counters; alternating lanes cannot repeatedly skip the winning parent. Family allocation
favours normalized improvement at the first changed objective and new partition/
blocker information per replay second, with exploration and a starvation guard.
This scheduling reward never changes the lexicographic winner ranking. Duplicate or
invalid proposals do not consume a replay budget slot.

While no fully solved configuration exists, after 64 completed trials without an improvement in goal/outside-impact metrics
(with a smaller patience for smaller budgets, at least 24), the solver refines
around the retained beam. Refinement tries measured brackets, smaller steps and
reverting unnecessary changes. Up to 24 completed refinement trials run; material
improvement resumes exploration. Otherwise it runs a distant restart, refines again, and resumes unconsumed
exploration candidates. Later plateaus can restart again. Restart batches grow
from 8 to at most 32 completed trials, all within the global budget. They rotate
the incumbent, alternative construction states and baseline, continuing each
parent's unconsumed restart stream rather than replaying its prefix. Joint probes
cover pairs, four gates and whole face/body/View/local/global parameter groups,
with measured mechanism recipes and crossovers between retained parents. Stagnation alone does
not end an unsolved search. Set `execution.solver.stop_on_stagnation: true`
(v1 `execution.solver_stop_on_stagnation`) or pass `--stop-on-stagnation` to
retain bounded early stopping; `--no-stop-on-stagnation` overrides that setting.
Before deciding that candidates are exhausted or starting final polishing,
parallel search drains outstanding results and reconsiders new parents. Patch-size tie-breaks alone do not reset patience. New admissible, retained
construction milestones can reset patience and reserve four descendant trials.
These use fixed goal scene/core counts and fixed cohort admission, authority and
support evidence. Only a new high-water mark on a baseline-known metric counts;
repeating a milestone, changing sampled witnesses or producing an inadmissible
state does not extend patience. These rewards never change winner ranking.
`search.intermediate_progress_events`, `mechanism_parents`, `restarts` and
`restart_trial_allowance` report the exploration work.
The configured replay limit and proposal-attempt guard always remain in force.

`search.stop_reason` explains budget exhaustion, stagnation, exhausted candidates
or interruption. `beam_width`, `peak_beam`, `beam_trials`, `pruned_trials`,
`stagnation_patience` and `refinement_budget` expose the search limits.
`search.executed_by_family` and each trial's `search_family` show actual allocation.
`search_phase` is `baseline_exploration`, `adaptive`, `bidirectional`, `refinement`,
`restart`, `tightening`, `minimization`, or `robustness`. `search_parent` and `search_strategy` explain the origin, including
`measured_blockers`, `coordinate_probe`, `boundary_probe`, `crossover`,
`local_refinement`, `restart_probe`, `tighten_boundary`, `tighten_joint`, `parameter_ablation`, `robustness_probe`, and optional `tpe`. `search.tested_hybrid_values` includes
only completed trials, including baseline, never interrupted proposals.

Each trial's `solver_feedback` contains query-stage blockers, separation intervals
and retained quality measurements. The selected trial's feedback is also available
in `explanation.solver_feedback`. Query comparisons include all competing cores,
but the report retains desired routes and compact unwanted witnesses rather than
a full corpus matrix. The solver reads `max_candidate_pairs`, `max_witness_comparisons`
and `plan_mb` from `execution.rebuild.body` in the effective execution profile.
Each diagnostic pass counts its own work separately from replay. The query observer
tracks its work across passes within a trial, and local body hints divide their
witness budget across goal sets and scenes. Raising these limits can increase the
time spent measuring hints. If the query observer exhausts its budget, it discards the
partly measured query, reports `truncated`, `truncation_reasons` and
`skipped_query_visits`, and continues with complete hints and independent probes.
An incomplete competitor scan never supplies a supposedly safe gap. Production
replay and reference-pair evidence retain their existing explicit budget errors.

Hybrid proposals use qualified retained face/body banks, independent cue support,
confirmed body appearance modes, original merged-core guards, co-presence, and
competitors both in other requested sets and outside the goals. Joint proposals
clear multiple measured gates together, including a measured competitor margin;
they do not average face and body scores. Supported body modes contribute a
threshold that covers every mode on both sides, avoiding an unnecessarily low
minimum across unrelated clothing looks. All these hints remain subject to full
replay, including mode reconstruction under the new thresholds. Tightening as
well as loosening gates is explored around measured score/support boundaries.

After each trial, observation IDs map the original sets to their rebuilt
identities, including split members and cross-set conflicts. The sets remain
separate when collecting feedback. New hybrid measurements and proposals feed
the next trials. No goals are passed to the production matching rules. Missing
body features or original-core evidence are reported; reducing `min_support`
never invents independent observations. Model, pose/association, collection,
consolidation scope, execution and storage settings are not tuned. Existing
compatible person embeddings are required; the solver never loads SapiensID or
downloads weights to fill gaps.

`measured_hybrid_evidence` describes the initial retained state. Each trial's
`hybrid_solver_evidence` contains the rebuilt measurements, independent support,
body-mode boundaries, missing references, pair blockers and nearest competitors.
These diagnostics are hints, not impossibility proofs. Hybrid diagnostics inspect
only pairs touching the goals, retaining target-pair proofs and the nearest
competitor per target instead of an all-library pair matrix. The configured
SapiensID `reference_mb`, `plan_mb` and `max_candidate_pairs` budgets also
bound this work; exceeding them fails explicitly.

Reports include final destinations, missing/withheld counts, conflicting trials,
recorded decision reasons and available numeric decision measurements. Measured
reference pairs include their weakest observation IDs; these are diagnostic
witnesses, not standalone proofs that a whole replay must merge.

`best_result` contains the selected trial, its YAML patch, `changed`, `admissible`,
`fully_solved`, and `unmet_conditions`. Its `quality` is `fully_solved`,
`partial_solution` (admissible, with an incomplete merge),
or `best_effort` (preservation or separation also fails). Identity-mode unmet
conditions identify `empty_identity_set`, `set_scene_not_preserved`,
`incomplete_identity_set` and `cross_set_merge`, with pooled core support and
per-scene destinations. Member representation and soft-budget excess are diagnostic
fields, not unmet conditions. Strict mode retains missing/withheld/split/empty sample conditions.
`explanation.unresolved` repeats this list. `goal_diagnostics` identifies the
policy, strict success/separation and soft losses; YAML comments include this
distinction even when identity-mode `fully_solved` is true. For compatibility,
`recommendation` is populated only when a changed configuration wins;
`best_result` also represents an unchanged baseline. The top-level status remains
`baseline_retained` for an admissible partial baseline, while its quality is
`partial_solution`.

`--yaml-output` requires `--solve` and by default writes the selected complete configuration,
including best-effort and unchanged-baseline results. YAML comments identify the
trial, quality and unmet condition types; the JSON report contains the details.
For a partial input scope, YAML comments also identify the reduced validation
scope. Use the report's `run_argv` to replay exactly the validated scenes;
including excluded or recollected scenes requires revalidation.
Relative model/database/names paths become absolute so the exported file can be
relocated. Outputs must be distinct new files.
For a full export, `run_argv` gives the exact scene selection as an argument array, avoiding shell
quoting differences. Code/configuration/evidence hashes record the tested state;
changed inputs require revalidation. Stash publication itself is not simulated.

Use `--yaml-mode diff` to save only changed keys relative to the solver's **input
baseline**, including its defaults and command-line overrides. This is independent
of the mutation relative to the previous trial shown in console logs:

```powershell
python stash_ai.py recognition report-merge --face-config facial_recognition.yml --performer-set 123,456,789 --performer-set 234,567 --solve --yaml-output merge-diff.yml --yaml-mode diff --output merge-goals.json
```

For example, a winner changing only one SapiensID gate produces this YAML body:

```yaml
version: 2
matching:
  hybrid:
    face_floor: 0.76
```

The diff omits unchanged keys, path rewrites and schema metadata. An unchanged
baseline produces `{}`. V2 full exports, diffs and report YAML proposals follow
the section and parameter order in `facial_recognition.yml`, including nested
settings. Diffs keep only the changed keys in that order.
Comments retain the winning trial, unmet conditions,
partial input scope and baseline configuration hash. Merge the changed leaf values
into the original configuration, keeping other keys and input overrides; the diff
is **not a standalone `--face-config` file**. The JSON report records
`yaml_export_mode: diff` and `yaml_diff_baseline` with the baseline path and hash.
It omits `run_argv` for a diff; use `simulation.selection` for the validated scenes
when running with the merged configuration. `--yaml-mode full` retains the default
complete, relocatable output.

Both formats support atomic winner updates, Ctrl-C, partial results and checkpoints.
With `--checkpoint` and no `--yaml-output`, the automatically named `.best.yml`
also uses the selected format. Repeat the same `--yaml-mode` on `--resume`; a
format change is rejected before updating the winner file. No YAML is written
until a baseline trial has completed.

Progress and the final best-result summary go to stderr, leaving JSON stdout
parseable. At the start of each trial, the solver prints every configuration
change relative to the **previously executed trial**, with the full YAML key and
old/new values. This includes restoring a parameter to the input configuration
when switching search branches. Skipped duplicate or invalid proposals do not
become the comparison point. `changes_vs` names that previous trial; `parent`
separately names the search ancestor, which may be an older trial or baseline.
For example:

```text
Merge solver baseline: start (input configuration)
Merge solver trial-1: start changes_vs=baseline parent=baseline
  sapiensid.matching.face_floor: 0.8 -> 0.785
Merge solver trial-2: start changes_vs=trial-1 parent=baseline
  clustering.max_anchor_pose_deviation: 0.2 -> 0.4
  sapiensid.matching.face_floor: 0.785 -> 0.8
```

Stage messages are throttled, so the last printed stage may precede a failure.
On a rebuild exception, the CLI also prints `Recognition replay trial-N; stage:`
with the last entered stage and up to five file/line/function locations. This
diagnostic is available with progress disabled and contains no frame locals or
embedding contents. The failed trial is not completed or exported; the last
completed winner remains in the YAML file.

Completed JSON trial records contain the same `previous_trial` and
`changes_from_previous` data (`parameter`, `previous`, `current`). The existing
`changes` and `yaml_patch` remain relative to the input configuration for export.
Every completed trial logs `best=trial-N best_number=N` (baseline is
number 0), using the same ranking as YAML export. JSON trial records carry
`best_trial` and `best_trial_number`. Each completion header is followed by a
summary and sample-detail lines per set describing **that trial's result**, even if a previous trial remains
the winner. The final summary uses the same fields for the selected winner and
also states the stop reason, replay count and unmet conditions. For example:

```text
Merge solver trial-12: complete disjoint=True best=trial-7 best_number=7 goal_policy=identity strict_disjoint=True
  Set 1: scenes_preserved=4/4 set_shared_coverage=50.0% set_fully_merged=False consolidated=2/4 identity_components=[2,2] represented=4/4 core_shared_coverage=50.0% soft_lost_or_reassigned=0 soft_budget_excess=0 largest_complete=2/4 complete_components=[2,2] assigned=8/8 (100.0%) shared_coverage=50.0% fragments=2 missing_obs=0 withheld_obs=0 missing_performers=0 withheld_performers=0 split_performers=0 empty_performers=0
```

`complete` in the header means that the trial finished. The old unnamed `(k,n)`
pairs are replaced by these explicit metrics:

- In identity mode, `scenes_preserved=k/n` exposes set preservation,
  `set_shared_coverage` is the strongest scene-normalized common destination, and
  `set_fully_merged` checks one destination's scene links and pooled core quorum.
  The JSON adds `missing_scenes`, `scene_support`, `set_core_destinations` and
  `set_core_required` for diagnosis.
- `consolidated=k/n` counts represented performers in the largest
  shared destination; `identity_components` shows these counts for every destination.
  `represented=k/n` counts performers meeting core and scene requirements, even if
  still separate. `core_shared_coverage` is equally weighted core support in the
  strongest common destination. `soft_lost_or_reassigned` and `soft_budget_excess`
  expose losses outside the set and excess over its pooled allowance. The member
  diagnostics and soft allowance do not determine admissibility or full success.
- `largest_complete=k/n`: the largest number of whole input performers sharing
  one output identity. A performer counts only if every original observation is
  present, assigned and in that identity. Four separate intact performers give
  `1/4`; two merged pairs give `2/4`; all four together give `4/4`. Destination ID
  and input order do not matter. The denominator counts unique identities after
  alias resolution.
- `complete_components`: counts of whole performers per output identity, sorted
  descending and including singletons. `[2,2]` exposes progress in both pairs;
  partially assigned or split performers are absent from this list.
- `assigned`: assigned/total original observations and their percentage, including
  missing observations in the denominator. `shared_coverage` instead averages each
  performer's share in the strongest common destination, weighting performers
  equally. These measures show partial progress when `largest_complete` is zero.
- `fragments`: the number of output identities containing any of the set's
  observations, including fragments of incomplete performers.
- `missing_obs` and `withheld_obs`: original observations absent from replay and
  present observations left unassigned, respectively. `missing_performers` and
  `withheld_performers` count affected performers; `split_performers` counts those
  assigned to multiple identities; `empty_performers` counts those with no original
  observations. These performer categories can overlap.

If four performers each have 99 of 100 observations in a shared identity and one
withheld observation, the log shows `largest_complete=0/4 complete_components=[]`
alongside `assigned=396/400 (99.0%) shared_coverage=99.0% withheld_obs=4
withheld_performers=4`. It can also show `consolidated=4/4 identity_components=[4]
represented=4/4`. Full identity-mode success depends on preserved set scenes and
the common destination's pooled core quorum, even when `represented` is lower.
`largest_complete` remains strict in both modes. `disjoint` is checked across sets
under the selected policy; internal consolidation alone does not certify separation.
`strict_disjoint` in identity-mode headers shows the original all-sample check.

Each set also lists the requested performer/identity IDs and resolved Stash
performer IDs, followed by face and SapiensID sample counters. For example:

```text
    Members: performer_ids=["900","901"] resolved_performer_ids=["900","901"] roles=input_config target=<output-identity-UUID> target_ties=1
    Face anchor: assigned=3/3 (100.0%) target=3/3 other=0 withheld=0 missing_obs=0 cross_set=0 fragments=1
    Face auxiliary: assigned=2/3 (66.7%) target=1/3 other=1 withheld=1 missing_obs=0 cross_set=1 fragments=2
    SapiensID anchor: ready=2/3 assigned=2/2 (100.0%) target=2/2 other=0 withheld=0 missing_obs=0 cross_set=0 fragments=1 unavailable=1 no_evidence=0 incompatible=0
    SapiensID auxiliary: ready=2/3 assigned=1/2 (50.0%) target=0/2 other=1 withheld=1 missing_obs=0 cross_set=1 fragments=1 unavailable=0 no_evidence=1 incompatible=0
```

`roles=input_config` means cohorts are fixed before search: anchors have strict
reference authority and satisfy the input configuration's anchor quality gates;
auxiliary samples satisfy query gates but not anchor gates. Both require complete,
non-rejected source observations. Other samples, including contextual attachments
with anchor-quality faces, rejected samples and samples below query gates, appear
in an `other` line when present. These are eligibility cohorts, not a claim that
every anchor was selected into a capped reference bank or kept that role in a
trial. Changing trial quality thresholds does not change their denominators.

- `assigned` counts final memberships, including assignments to other fragments.
  `withheld` means present in replay but unassigned; `missing_obs` means absent
  from the replay selection. Assigned + withheld + missing equals the denominator.
- All face/body role lines use the same `target`: in identity mode, a destination
  satisfying the full set goal if one exists, then highest scene-normalized evidence
  coverage and pooled core support. Strict mode prefers complete performers, then
  normalized evidence coverage and sample count. Exact ties use a stable UUID
  order; `target_ties` reports their count. This is a display choice and never
  forces recognition to use that identity. `target` counts samples there;
  `other` counts assigned samples in all other destinations. Their sum is assigned.
- `cross_set` counts samples whose destination also contains original samples
  from another requested set. It is a raw overlap diagnostic, can overlap
  `target`/`other`, and can be nonzero for tolerated noise in identity mode.
- SapiensID rows describe the **body evidence attached to the same observations**,
  using the same frozen roles and final identity assignments. `ready=n/total`
  counts retained features with the expected input contract. SapiensID assignment
  fractions use only these ready observations as their denominator. `unavailable`
  means collection recorded no usable body feature; `no_evidence` means no record;
  `incompatible` means only other contracts exist. A ready feature can still be
  absent from replay, reported as `missing_obs`. When disabled, the log explicitly
  prints `SapiensID: disabled`.

SapiensID does not have an independent identity assignment in the current hybrid
pipeline. A ready body's assigned status does **not** prove SapiensID caused that
match; the production decision evidence describes the route. Counts are raw
observations, not independent support votes or correctness estimates. These
diagnostics do not affect the solver objective or selection of the winner.
The same data is stored in each group's `sample_assignment` in JSON and restored
from checkpoints. The final summary, including Ctrl-C, uses the selected winner's
counts, even when a later trial performed worse. Metadata is read once during
goal resolution without loading body vectors, crops, models or additional media.

`--progress-style off` suppresses solver messages. Ctrl-C during replay search
preserves completed trials and their best result, writes that winner to
`--yaml-output` when supplied, marks the result interrupted, and exits 130. This
also applies during local refinement or after a losing trial; the last trial is
not automatically the winner. Incomplete trials are never eligible for selection. If no trial
completed, status is `no_completed_trials`, `best_result` is null and no YAML is
exported. Interrupting initial goal preparation may stop before a report exists.
Runtime uses configured rebuild workers and RAM budgets; GPU
inference is not repeated. Performance on a large library must be measured locally.

Solver diagnostics retain a configuration/evidence fingerprint, producing trial,
active parameters, and a trace combining terminal assignments, actual hybrid
query choice/co-presence/support decisions, and measured reference blockers.
Descendants use their parent's proposal and option snapshots. Diagnostic query
slots rotate across sets, performers and scenes before replay-order traversal;
partial comparison budgets never certify an unmeasured competitor gap.
Run `python -m benchmarks.benchmark_merge_solver --max-trials 100` for deterministic
face, auxiliary, disjoint-set, missing-body, quality and body-mode cases. Its JSON
records best-objective trajectories, first solution, elapsed time and 10/50/100
trial milestones. Synthetic timings do not predict a user's library runtime.

Joint separation retains each unwanted witness's face/body/support vector and
searches bounded combinations where every desired route passes all gates and
each unwanted route fails at least one gate. Scalar overlap no longer suppresses
multi-gate proposals. `joint_constraints` records unresolved witnesses and pruning;
these are frozen diagnostics, not global infeasibility proofs. Strong fragment
bridges, bounded crossovers between beam states and coupled refinement complement
the full-set proposal. Production complete-core guards always remain authoritative.

Search now distinguishes parameter values and blocker signatures within the beam.
Pair consolidation fractions break ties after the selected policy's
common-destination metrics; preservation and set separation retain priority. Mutation magnitudes use
parameter scales (fractional thresholds, support, pixels and sharpness). Operator
and family allocation account for improvements, replay time and rejected proposals.
One restart of at most eight completed experiments explores distant measured
values before final stagnation; it never discards the best completed result or
extends `--max-trials`. Search metadata includes operator statistics and restart
counts. Every trial still logs its changes against the previous executed trial.

## Mechanism construction experiments

Ordinary search shares a bounded scenario generator with Inspect Scene.
The `mechanism_plan` operator can construct a supported strict View and combine
its admission, core support and cohesion requirements with a downstream face or
hybrid proposal in one replay. It also compares local body formation followed by
global face/View matching with local face support followed by global body
matching. These local/global experiments retain the loaded global similarity
floors; they include a variant preserving global body matching and an isolation
variant disabling it. Strict checks still apply. Body-first/face-first is an
ordering choice, so changing it does not disable a protected route.

`solver_feedback.mechanisms` records sampled cohorts, concrete witness IDs,
independent support, cohesion, missing measurements, reference authority and
the proposed stages. Measurements use at most 128 retained face rows and 16
cohorts per replay, balanced across goal sets and prioritizing unresolved evidence.
Duplicate pixels/timestamps do not create extra support. Superseded scans,
foreign models and missing embeddings cannot contribute. `truncated` and
`missing_retained` make incomplete diagnosis explicit. A supported sampled
cohort is a construction milestone, not proof that production emitted a View
or accepted a merge. Contextual and auxiliary memberships do not acquire
strict reference authority from the solver's labels.

Up to two slots in the existing beam may retain admissible configurations that
improve a cohort's admission, strict rooting or support relative to baseline,
even when the final partition has not improved yet. These states get follow-up
experiments, reported in `search.mechanism_parents`. The incumbent remains in
the beam; milestones do not change winner ranking or reset stagnation patience.
There is no reward for the number of Views. Final selection, exclusions,
collateral limits and the total replay budget remain unchanged.

`search_mechanism` identifies the chosen scenario and its stages on completed
mechanism trials. Compact reports retain bounded formation diagnostics. Every
candidate still passes config validation, retained-contract checks and the full
production replay; the source database and input YAML remain read-only.

## Targeted merge trials

After baseline replay, `--targeted-trials 8` (default) first tries measured routes
for each unsolved set. The allowance is capped at one third of non-baseline
slots, rounded down, with one targeted trial allowed in a two-trial run. These
trials consume `--max-trials`; they do not add rebuilds outside that budget.
`--targeted-trials 0` disables this lane. To disable both early lanes, also set
`--feasibility-trials 0`.

`solver_feedback.targeted.sets` reports current fragments, their scene links,
missing target scenes, pooled core deficit, and observed blockers per historical
performer. Performers are diagnostic addresses, not preservation obligations:
identity mode still permits weak samples or an entire historical identity to
disappear when the pooled set retains the required core and scene support.
Strict mode still requires every original observation.

Candidates use measured face, hybrid and independent-body boundaries. Query
routes can lower face/body/support gates together; admission routes can recover
retained samples filtered by quality, including body samples that currently have
no identity. Linked face/body alternatives count once. No missing model features
are fabricated and measurement contracts remain unchanged.

The lane rotates between sets and reads the best completed parent's current
diagnosis. After a useful admission or merge, subsequent routes therefore use
the rebuilt references and fragments. Equivalent YAML patches share one replay;
complementary bridge proposals can connect multiple fragments at once. A connected
pair graph is only a candidate, never proof that production complete-core checks
will accept the whole set. Every candidate runs the full production replay with
all competitors, set-separation requirements, scene exclusions and outside-impact
limits. The winner uses the original goal policy.

Console trial headers identify the set, route, involved performers and blockers;
JSON includes `search_target`, `search.targeted` and the bounded candidate list.
At most 16 candidates per set and 64 overall are retained. If no usable route
remains, or the allowance is consumed, search falls through to construction
probes and ordinary optimization. A new best state may offer additional targeted
routes within the remaining allowance. Failed targeted trials or truncated
diagnostics never establish global impossibility. Resume requires the same
`--targeted-trials` setting as the original checkpoint.

The retained-evidence benchmark accepts `--targeted-trials 0` or `8` for comparison.
In three alternating runs per mode with `--max-trials 12`, both modes solved all
six synthetic cases. Counts below include baseline:

| Case | First solution, targeted off | First solution, targeted on |
| --- | ---: | ---: |
| Face | 2 replays | 2 replays |
| Hybrid query | 2 | 2 |
| Disjoint sets | 6 | 2 |
| Missing body | 2 | 2 |
| Admission quality | 3 | 2 |
| Body modes | 2 | 2 |

For disjoint sets, median cumulative replay time to first solution fell from
0.529 s to 0.171 s; for admission quality, from 0.118 s to 0.089 s. The diagnosis
has overhead: the same-count face case took 0.124 s versus 0.101 s, and full
12-trial runtime including polishing did not consistently improve. These small
synthetic fixtures do not establish a speedup on a real library. Raw repetitions
and timing scope are in `benchmarks/results/merge_solver_targeted_comparison.json`.

### Validating a finalist on back views and entangled people

Pass `--solver-validation holdout.json` to `report-merge --solve`. The solver
excludes all versions of the listed scenes from its private training snapshot,
selects its winner and then replays the held-out scenes. The default is the
configured recognition database. An optional `database` path can point at a
separate holdout database with the same scope and encoder namespace. Example:

```json
{"scenes":["42"],"observations":{
  "face-A":{"truth":"Alice","slices":[]},
  "observation-A":{"truth":"Alice","slices":["back","entangled"]},
  "observation-B":{"truth":"Bob","slices":["entangled"]}},
 "partner_sets":[["face-A","observation-A","observation-B"]],"series":[["42",8,12]]}
```

The report compares baseline and winner on the supplied observations, including
coverage, extra fragments, false merge pairs and pair recall. Include both people
in an entangled cue and keep difficult negatives. Up to three inclusive, zero-based
cue windows are removed one at a time in disposable full replays. If omitted from
the manifest, windows come from the winner's recorded body-view tracks when
available. The omission report excludes removed labels from both comparison
metrics and counts lost and newly joined relations among the remaining labels.

Partner triples report recovered target relations and false joins to the named
partner, including counts per performer. Multiple projections of a person in the
same cue have one vote per relation. Recovery requires agreement across those
projections, and any false join counts. Primary metrics and omission deltas use
accepted production memberships. Provisional proposals have separate metrics.

A multi-scene holdout also replays the frozen finalist one scene at a time in two
opposite orders, ranking scenes by usable face cue coverage and labelled rear cues.
Each order reports the lost and newly joined pairs and coverage changes against the joint replay.
Cue omissions run twice: once as a rejected observation and once as an empty physical cue.
Both retain VTT cue markers, and both exclude omitted labels from the comparison.

To measure turns, label one performer's front, back and returning front in the same scene.
For crossings, label both people before, during (`entangled`) and after the crossing.
Rates use observed labelled sequences; zero available sequences produce an undefined macro rate.
A missing ID during contact can recover at the end. A swap to the partner fails that crossing.
Body-track diagnostics include the scene, cue, peer, measured value and its actual threshold when available.

### Physical cue and contact validation

The holdout report includes one vote per scene, cue and labelled performer in
`metrics.physical`. A face and body assigned to different IDs produce a
projection conflict and an unresolved physical vote. The baseline and finalist
also record distinct labelled people whose accepted projections share any ID
in the same cue. The verdict lists each newly affected scene, cue and pair of
people under `measures.new_shared_owner_pairs.pairs`. Any new pair blocks YAML
export, including when the finalist fixes a different pair. This check applies
to all resolved observation labels and works without `partner_sets`.

When either joint replay assigns conflicting owners to one person's face, body
or other projections, the verdict also checks that appearance against different
labelled people across all cues and scenes. If the finalist joins two appearances
whose accepted owners were disjoint in the baseline, the verdict is `regressed`.
The report gives one pair of scene, cue and truth addresses under
`measures.new_conflicted_owner_join.witness`. Repeated projections count as one
appearance. Renaming a replay's identities preserves its ownership relations.

When neither joint replay assigns any labelled observation, the verdict is
`insufficient_coverage` unless another measured regression takes precedence.
Either status withholds YAML and records the reason in the JSON report.

Sequence reports keep the continuity count and also report `own_id_turns` out of `anchored_turns`.
The latter requires an independent accepted strict face reference and checks
whether a partner shares that ID during the annotated turn.

An optional `visible_people` object in the validation manifest can label a
missing body using source VTT pixel coordinates. Its keys are selected scene
IDs and zero-based cue numbers. For example:

```json
{"visible_people":{"123":{"121":[{"truth":"A","point":[70,90]},{"truth":"B","point":[160,100]}]}}}
```

The `detection` report counts expected people, missing and duplicate poses,
and ambiguous poses independently of the membership replay. Identity evaluation uses explicit
observation labels and bodies that can be bound to a labelled torso point.
An explicit observation label takes precedence over geometry. Face and body
labels for one person in a cue share a physical vote. A person without an
observation counts toward the coverage denominator. Only a labelled strict
face can establish a reference identity.
Explicit omission windows take precedence over automatic scenario selection.

The holdout groups each labelled visible performer and cue into one outcome. The
report counts correct identities, foreign identities, new fragments, withheld
people and missed detections. An assigned person without a unique strict face
reference has a separate unknown-reference outcome. Two-sided turns require
strict faces at both boundaries of the continuous episode. Single-sided and
remote face references have separate counts.

When a visible labelled pair has two distinct retained bodies and a usable
face association, the holdout also swaps their face associations in one private
replay. It rebuilds the hybrid projections and reports changed memberships in
later cues and other selected scenes. The source database is opened read-only.

Contact interior outcomes distinguish correct, withheld, partner, other foreign and
unscorable references. Endpoint recovery remains a separate measure. A labelled strict face
may set `"reference": true` to score a split owner relative to a designated reference.
The independent verdict records coverage and baseline/finalist counts in JSON and exported YAML.
Up to three distinct contact episodes are perturbed separately in both private replays.
Threshold proposals use a bounded two-person path when both goal owners are labelled
in consecutive cues of the same measured shot. The proposal is validated by the usual full replay.

### Comparing body recognition strategies

Both bundled profiles enable `execution.solver.compare_scene_strategies`. With
body identities enabled, ordinary `--solve` now screens strategies on training
goals without requiring a holdout. Use `--compare-scene-strategies` to request
the comparison with another profile. Add `--solver-validation holdout.json` for
independent validation after winner selection. Without that manifest, the result
contains training replays only and makes no holdout-quality claim.
The holdout compares sixteen named strategies, including a matched pair that
toggles `matching.body.identities.body_first_matching`. Training reuses
equivalent configurations within the trial budget. Four matched controls toggle face and body scene support independently
with paths and face endpoints enabled. The other families compare local paths, endpoints and fixed
or evidence-weighted context. Use at least 20 trials for finalist refinement; labelled roster returns
and partner exclusions supply bonus and margin boundaries on training scenes.
The `holdout_validation.scene_strategies` rows give the effective settings,
physical coverage, accepted fragments per labelled performer, own-ID turns,
contact exits and partner swaps. Training merge goals select two strategies for the same held-out omission, contact and import-order replays. The `entrant` slice labels newly appearing performers. Ordinary labelled cues contribute physical coverage, false joins and fragmentation to the verdict.

Use `--goal-policy identity-physical --physical-pair FACE_ID:BODY_ID` to label
one training vote whose face and body have different baseline assignments.
Repeat the option for more pairs. Both observations must come from the same
current scan and cue. The face must belong to a selected goal. The label
overrides its automatic physical alternative during goal scoring.

Each omitted cue window now has a `damage` result for baseline and winner.
It counts correct same-person pairs lost outside that window and incorrect
cross-person pairs introduced by its omission, grouping projections by physical
person and cue. The independent verdict includes both measures.

### Measuring a labelled retained sample

Run `python -m benchmarks.benchmark_recognition_retained --config facial_recognition.yml --validation holdout.json --workers 1`.
The benchmark uses the same verified scan heads and physical labels as holdout validation. Each labelled person counts once per scene and cue. A visible person without a matching observation reduces coverage. Cold and cached copies report physical coverage, fragments per performer, false joins and false splits as separate pair counts, partner swaps, elapsed time, sampled peak RSS, SELECT count and fetched rows. Source images and model inference are outside the measurement. The synthetic 10,000-scene index control runs with `python -m benchmarks.benchmark_rear_index --profile library --scenes 10000`.

Rear recovery narrows candidate scenes to 16-cue blocks with conservative gallery bounds. Blocks connected by an original owner are re-evaluated together. Eligible face endpoints keep their block active even when body similarity is low. The counters `rear_fragments_examined`, `rear_fragments_skipped` and `rear_fragment_queries_reused` are available with rebuild profiling.

Use `--include-performer-observation PERFORMER_ID:OBSERVATION_ID` to require
a retained physical observation (including provisional rear views) to follow a
goal performer during replay. Use `--include-performer-track PERFORMER_ID:BODY_ID`
to freeze the current anonymous track containing that body. Both options are
repeatable. Labels require independent retained observations of the performer.
The report records the scene and exact frozen addresses. Regenerate labels
after replacing the source scan.

The labelled holdout also runs eight combinations of formation order, the
extended track graph and turn recovery. Protected entrant stress cases compare
both formation orders with the other controls held constant. The sequence
report counts losses still open at the end of the labelled track and returns
under another identity. Matching uses cue order and measured shot evidence.

For an external, manually labelled VTT set, run
`python -m benchmarks.benchmark_fragment_pipeline --config facial_recognition.yml --real-holdout holdout.json --scope SCOPE`.
Use the retained database and observation IDs from the same scan in the holdout
manifest. Include a labelled rear turn, contact and a brief entrant alongside a
persistent partner. For synthetic sensitivity runs, use `--varied-crops` and
`--occupancy periodic|spread|burst|random`.

A small real-video control is included in `benchmarks/data/pedestrian_vtt.json`.
Its hand-labelled boxes use anonymous track names. Download the referenced
OpenCV sample video and generate the exact sprite and timestamps with
`python -m benchmarks.pedestrian_vtt prepare vtest.avi sample`.
Scan the scene with that VTT and use
`python -m benchmarks.pedestrian_vtt bind --config facial_recognition.yml --scope SCOPE --scene ID --signatures sample/signatures.json --output holdout.json`.
The binder checks measured frame signatures and records each annotated person in
`visible_people`, including missing detections, ambiguous associations and detections
without usable embeddings. All three count towards physical coverage. A scene with
no bound addresses has insufficient identity evidence for a holdout verdict.
Positive track goals use owner switches and longest unmatched runs to break ties
after evaluating existing goal and safety criteria.

### Sharpness during merge search

The solver keeps each numeric face query, face anchor and body anchor sharpness
floor positive, including the fallback and both components in split mode.
Broad relaxation probes use positive measurements from compatible goal
observations, preserving an already lower input threshold. Measured or
exploratory positive intermediate values remain searchable. Without a positive
measurement it uses the positive input value or the smallest positive
six-decimal search value. An active zero in the input is repaired before the
first eligible replay and is included in the exported patch. This applies in
both strict and non-strict search. Optional null gates, dormant split components
and scan collection settings retain their input semantics.

### Goal-first search (experimental)

Add `--solver-goal-first` to an existing `report-merge --solve` command to screen
search proposals on goal scenes before committing a full trial. For example:

```powershell
python stash_ai.py recognition report-merge --solve --performer-set 900,901 --split-performer 902 --solver-goal-first --max-trials 40 --checkpoint goal-first.json --profile-json goal-first-profile.json
```

After the full baseline, the solver selects complete compatible training scans.
Each merge fragment contributes a scene, with priority for missing scenes,
frozen references and core deficits. A split contributes its named examples
and another source scene when available. Additional scenes provide observed
recipients, competing identities and support. The panel starts at up to four
scenes and can grow to eight when the goals need more scenes or the local
baseline has insufficient evidence. The panel can use at most half the training
scans. If the required scenes do not fit, search goes directly to full trials.
Holdout scenes stay in their separate validation snapshot.

A local merge or split, or progress on any unresolved goal relative to the
local baseline, gives a proposal priority for full replay. Split previews score
the sampled physical observations, including linked faces and bodies, valid
recipient performers, separation of assigned examples and remaining source
assignments. Withholding is allowed. Other proposals enter a FIFO queue. The
oldest gets a full replay when four proposals are waiting, after four full
trial slots, or during plateau refinement and frontier exhaustion while budget
remains. Once a full trial solves the goals, tightening can nominate any
unexecuted patch again. Feasibility controls and finalist checks use full trials.

`--max-trials` limits full attempts, including the baseline. Previews add work
outside that limit. Only full trials determine winners, collateral impact, and
YAML output. The JSON `search.goal_first` reports selected scenes, local replays,
restored scores, deferrals, revisits and pending proposals. Dispatched candidates
carry `goal_first_dispatch` when local progress or a revisit selected them.
The checkpoint records the screening scores so `--resume` reconstructs the
queue with the same mode. A larger `--max-trials` can extend the search.

For a comparison, run both modes on the same retained scans and use separate
checkpoint and profile paths. Compare wall time to the first fully solved trial
and the best full result at equal elapsed time. Small panels can miss cross-scene
support or a surviving split source. Returning to deferred proposals gives those
configurations another opportunity within the full-trial budget.

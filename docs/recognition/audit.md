# Recognition audit

## B01 r1

Approved against [main at fcb1bfa](https://github.com/StormThatComes/stash_ai/commit/fcb1bfa44b674637f31d923fbce66b728add28f1). Use the Commits and Checks tabs on each pull request for the current head and its CI result.

| Findings | Branch and pull request | Base | Acceptance evidence |
| --- | --- | --- | --- |
| F01 | [A · audit/b01-holdout-labels](https://github.com/StormThatComes/stash_ai/pull/1436) | main | The same six held-out person appearances block export after nine new false merges for explicit, mixed and point-only labels. |
| F02, F03 | [B · audit/b01-face-decisions](https://github.com/StormThatComes/stash_ai/pull/1437) | main | Switching matching policy A/B/A/A preserves current terminal decisions. Every retained weak face receives an auxiliary or withheld decision. |
| F04 | [C · audit/b01-portrait-scan-heads](https://github.com/StormThatComes/stash_ai/pull/1435) | main | A partial head alone selects zero people and issues zero image mutations. A reactivated complete scan qualifies again. |
| F05, F06 | [D · audit/b01-retained-benchmark](https://github.com/StormThatComes/stash_ai/pull/1438) | A | The retained snapshot follows a reactivated scan. Three assignments and one missing person give 75% physical coverage in both cache modes. |

Synthetic checks reproduced the six findings on the audited revision. The fixed positive solver case produced identical decisions for nine observations in replay and ordinary recognition. A legacy ready checkpoint recovered three withheld decisions using retained embeddings. The active portrait and benchmark cases are recorded in their respective PRs.

All four PRs are on main at 74f3b86. D was retargeted to main after A merged.

Validation uses synthetic media, retained embeddings and temporary SQLite databases. Production-scale inference, model or threshold changes and operations on existing user data are outside B01. Reverting A also requires reverting D if both have landed.

## B02 r1

Approved against [main at 74f3b86](https://github.com/StormThatComes/stash_ai/commit/74f3b86f46e1f9603554ceb693e42d9c8d8e320a) after all four B01 PRs merged. Commits and Checks on each PR identify the tested head.

| Findings | Pull request and branch | Base | Synthetic acceptance evidence |
| --- | --- | --- | --- |
| F07, F08, F18 | [A · audit/b02-body-evidence](https://github.com/StormThatComes/stash_ai/pull/1439) | main | Repeating a dependent cue preserves the next owner's assignment. Combined looks respect the configured minimum. A second feature from identical pixels retains its cohesion veto. |
| F09, F19 | [B · audit/b02-solver-body-hints](https://github.com/StormThatComes/stash_ai/pull/1440) | A | Local hint scores agree across 256 and 257 references. In two crossing scenes the planner offers the threshold only for the path that preserves both labelled owners. |

A versions derived body decisions and scene plans. The next selected rebuild uses retained embeddings and refreshes publication eligibility. Historical aliases may need all affected scenes selected. Solver journals include the code fingerprint and require a new run after these changes. The batch leaves the embedding format, input models, default thresholds and execution profiles intact.

Review A first. After its merge, rebase B on main and verify the new head. Revert B before A if both have landed. Restoring previously computed decisions requires rebuilding the relevant scenes. Changes already published to Stash require separate handling.

## 227eab5/B01 r1

Approved against [main at 227eab5a](https://github.com/StormThatComes/stash_ai/commit/227eab5a069d97616ad98a34da5ad7f8289432c0). This batch uses finding IDs F33–F38. The Commits and Checks tabs on each pull request identify the current head and verification result.

| Findings | Pull request | Base | Synthetic acceptance evidence |
| --- | --- | --- | --- |
| F33, F34 | [A · Preserve manual scene links](https://github.com/StormThatComes/stash_ai/pull/1442) | main | An interrupted REMOVE followed by a manual re-add issues one REMOVE in total. A manual 33rd performer stays unmanaged after one 32-ID batch. |
| F36 | [B · Reject new shared ownership](https://github.com/StormThatComes/stash_ai/pull/1443) | main | Strict validation with ordinary or partner-annotated labels withholds the same finalist for a new pair in scene 11, cue 3. The clean control exports YAML. |
| F38 | [C · Invalidate cached body appearances](https://github.com/StormThatComes/stash_ai/pull/1441) | main | After the mixed-mask penalty changes from 0 to 0.1, the worker, private replay and ordinary rebuild agree on all 14 assignments. |
| F35, F37 | [D · Preserve independent witnesses and corrected face provenance](https://github.com/StormThatComes/stash_ai/pulls?q=is%3Apr+head%3Aaudit%2F227eab5-global-body-evidence) | C | Repeating a crop changes neither the intended merge nor the intended split. Correcting a contact pointer preserves the other person's face and restores the legitimate cross-scene alias. |

Review and merge A, B, C, then D. Rebase D on main after C lands and verify its new head. C and D version derived recognition results. On an existing database, select all scenes of a historical merged component together to re-evaluate its alias. Rebuilds use retained embeddings; the test suite uses temporary SQLite databases and a simulated Stash. Revert D before C if both have landed. Restoring previously computed decisions requires a controlled rebuild, and previously published Stash mutations require separate handling.

## 350c476/B01 r1

Approved against [main at 350c476](https://github.com/StormThatComes/stash_ai/commit/350c476b8e0f22f820f2154b27bb1d93c912b6af). Each branch targets that base independently. The linked pull requests track the implementation and checks.

| Findings | Pull request or branch search | Approved scope |
| --- | --- | --- |
| F70, F71 | [A · Holdout coverage and ownership](https://github.com/StormThatComes/stash_ai/pulls?q=is%3Apr+head%3Aaudit%2F350c476-holdout-coverage) | Withhold solver YAML for zero accepted labelled observations or a new false join involving a conflicted appearance. |
| F60 | [B · Scan policy for publication](https://github.com/StormThatComes/stash_ai/pull/1446) | Check the collection policy of the current scan when planning and applying a scene link. |
| F80 | [C · Retained crop representations](https://github.com/StormThatComes/stash_ai/pulls?q=is%3Apr+head%3Aaudit%2F350c476-retained-crops) | Restore a verified JPEG and its matching metadata together, including affected historical crops. |
| F90 | [D · Windows lifecycle shards](https://github.com/StormThatComes/stash_ai/pull/1445) | Move the solver progress module from full Windows core shard 1 to shard 3 with identical collected tests. |

Solver journals include the recognition code fingerprint. Start a new solver session after updating that code. Earlier YAML files can be validated against retained observations before using them for a new decision.

## 350c476/B02 r1

Both branches target [main at bd937815](https://github.com/StormThatComes/stash_ai/commit/bd937815c2acc2ddcc81f2248fead1f864bc318d), which includes all four preceding B01 changes. Review E, then F. Each pull request records checks for its own head.

| Finding | Pull request | Acceptance evidence |
| --- | --- | --- |
| F61 | [E · Retry orphan cleanup after a failed ownership check](https://github.com/StormThatComes/stash_ai/pull/1449) | A known failure before sending the delete can be retried after fresh ownership checks. An uncertain delete still requires observation. |
| F62 | [F · Read historical recognition schemas](https://github.com/StormThatComes/stash_ai/pulls?q=is%3Apr+head%3Aaudit%2Fbd937815-historical-reads) | Read-only reports and plans accept v13/v14. Evaluation validates the declared schema, including v10. Publication from v13/v14 requires a separate database upgrade. |

Updating the recognition code changes the solver checkpoint fingerprint. Start a new solver session when continuing from an earlier code version. The checks use synthetic evidence and temporary databases.

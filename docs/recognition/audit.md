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

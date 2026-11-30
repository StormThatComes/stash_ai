# Recognition audit

## B01 r1

Approved against [main at fcb1bfa](https://github.com/StormThatComes/stash_ai/commit/fcb1bfa44b674637f31d923fbce66b728add28f1). Use the Commits and Checks tabs on each pull request for the current head and its CI result.

| Findings | Branch and pull request | Base | Acceptance evidence |
| --- | --- | --- | --- |
| F01 | [A · audit/b01-holdout-labels](https://github.com/StormThatComes/stash_ai/pull/1436) | main | The same six held-out person appearances block export after nine new false merges for explicit, mixed and point-only labels. |
| F02, F03 | [B · audit/b01-face-decisions](https://github.com/StormThatComes/stash_ai/pull/1437) | main | Switching matching policy A/B/A/A preserves current terminal decisions. Every retained weak face receives an auxiliary or withheld decision. |
| F04 | [C · audit/b01-portrait-scan-heads](https://github.com/StormThatComes/stash_ai/pull/1435) | main | A partial head alone selects zero people and issues zero image mutations. A reactivated complete scan qualifies again. |
| F05, F06 | [D · audit/b01-retained-benchmark](https://github.com/StormThatComes/stash_ai/pulls?q=is%3Apr+head%3Aaudit%2Fb01-retained-benchmark) | A | The retained snapshot follows a reactivated scan. Three assignments and one missing person give 75% physical coverage in both cache modes. |

Synthetic checks reproduced the six findings on the audited revision. The fixed positive solver case produced identical decisions for nine observations in replay and ordinary recognition. A legacy ready checkpoint recovered three withheld decisions using retained embeddings. The active portrait and benchmark cases are recorded in their respective PRs.

Review A before D. After A lands, rebase D on main and verify its new head. B and C can be reviewed independently. Merge requires a separate decision.

Validation uses synthetic media, retained embeddings and temporary SQLite databases. Production-scale inference, model or threshold changes and operations on existing user data are outside B01. Reverting A also requires reverting D if both have landed.

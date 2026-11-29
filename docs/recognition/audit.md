# Recognition audit

## B01 r1

Approved against [main at fcb1bfa](https://github.com/StormThatComes/stash_ai/commit/fcb1bfa44b674637f31d923fbce66b728add28f1). Each linked pull request records its current head, checks and review status.

| Findings | Branch and pull request | Base | Acceptance evidence |
| --- | --- | --- | --- |
| F01 | [A · audit/b01-holdout-labels](https://github.com/StormThatComes/stash_ai/pulls?q=is%3Apr+head%3Aaudit%2Fb01-holdout-labels) | main | The same six held-out person appearances block export after nine new false merges for explicit, mixed and point-only labels. |
| F02, F03 | [B · audit/b01-face-decisions](https://github.com/StormThatComes/stash_ai/pulls?q=is%3Apr+head%3Aaudit%2Fb01-face-decisions) | main | Switching matching policy A/B/A/A preserves current terminal decisions. Every retained weak face receives an auxiliary or withheld decision. |
| F04 | [C · audit/b01-portrait-scan-heads](https://github.com/StormThatComes/stash_ai/pulls?q=is%3Apr+head%3Aaudit%2Fb01-portrait-scan-heads) | main | A partial head alone selects zero people and issues zero image mutations. A reactivated complete scan qualifies again. |
| F05, F06 | [D · audit/b01-retained-benchmark](https://github.com/StormThatComes/stash_ai/pulls?q=is%3Apr+head%3Aaudit%2Fb01-retained-benchmark) | A | The retained snapshot follows a reactivated scan. Three assignments and one missing person give 75% physical coverage in both cache modes. |

Review A before D. After A lands, rebase D on main and verify its new head. B and C can be reviewed independently. Merge requires a separate decision.

Validation uses synthetic media, retained embeddings and temporary SQLite databases. Production-scale inference, model or threshold changes and operations on existing user data are outside B01. Reverting A also requires reverting D if both have landed.

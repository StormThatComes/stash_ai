## Reviewing RF instances

With the existing local masked KIM retry enabled, a rejected primary may try an unused instance that covers all positive prompts. With a peer, require a strong disjoint peer and global query IDs. Revalidate the alternative. Unknown prompts require independent evidence. Local retries preserve previously exclusive head and torso points when available.

`python -m benchmarks.recognition_mask_gates DIRECTORY` consumes local JSON, without weights. Supply seg_l and seg_xx arrays of {f, m} with proposal id, s and point (two booleans for independently annotated targets). Supply obs_base rows with key (frame followed by A or B), found, mask, maskstatus, maskreason. Only mask=target counts as isolated.

The test trial changes detector proposals. The secondary trial evaluates the lower reserve floor. The larger trial evaluates a different segmenter. Optional obs_{trial} and replay_15_{trial} JSON carry validation and final accepted, anchors, tp, fp respectively (use replay_15_trial for test). Missing downstream results are null. Raw point hits never authorize a retry or a production mask. Report any label-based selection of trial frames as a diagnostic bound.

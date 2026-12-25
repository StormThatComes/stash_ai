## Local RF retry review

The multi-person path with rf_contact_recovery and rf_detector_retry_score enabled uses at most two crop hints. Each covers at least 6% of the image with a short side of at least 100 pixels (scaled down on small tiles). An overlapping neighbour is required and near duplicates are removed. A hint has no ownership or admission rights. A confirmed single-person retry also has to preserve the original person's measured support.

For offline collection comparisons call `rf_retry_review.describe(record, config.data['sapiensid'], valid=foreground_mask(person) is not None)` for each owner in both runs. Pass the complete lists to `rf_retry_review.compare(before, after, score_floor)`. Match using detector bounds from the same proposal stream, never the final person index. Ambiguous duplicate bounds invalidate a comparison.

Only the strict decision may be used for a conservative replay. Replace the whole frame or keep the entire previous frame. Keep the new weak candidates query-only. The soft decision shows the cost of dropping three or more reliable joints. Both decisions preserve admission, mask availability, regional eligibility and clean witnesses. Neither makes a production identity decision.

# Contact review

Body quality records expose contact_review separately from overlap. Inspect the mask stage, available peers, risk signals, KIM limits and input region under decision details. Point roles compare surviving pose points against the stricter head-link test. The raw/ and diagnosis/ filters, kim_missing_mask and kim_unavailable use recorded decisions.

With foreground_probe set to audit, the reviewer recomputes silhouette signals from the final mask and requests the complementary encoder input also for separated bodies. This costs up to one extra encoding for an eligible body. Review flags alone cannot change membership. Masks with leg bands or multiple signals have priority over isolated width or area signals for limited retry jobs. Contact pose trials include elapsed seconds in detection audits only. Retained identity evidence stays deterministic.

To compare two retained runs, use `python -m benchmarks.recognition_contact_ab a.db a.json b.db b.json`. Each JSON maps unique, externally aligned sample keys such as scene/cue/role to the corresponding observation ID in that database. Include missing subjects on the side where they were found. Compare only the same source frames. The output shows unpaired subjects separately and reports region changes, availability and cap violations. A missing mask never supplies a full-crop measurement.

RF mask-first configurations with the affected retries, and foreground audit configurations, use a revised collection key. Existing evidence remains available as a historical competitor. Use a fresh collection to compare the new route with prior measurements.

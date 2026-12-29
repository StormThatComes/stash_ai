# Frozen gallery and batch diagnostics

Run `python -m benchmarks.recognition_gallery_trials scores.json --threshold .360113 --margin .009 --open-set` with precomputed scores. These values reproduce one experiment. Use the actual profile when evaluating a different bank.

The input is a JSON list of scenes. Each scene includes a scene ID, ordered frames and links. Each frame maps unique observation strings to rows containing geometry in original image coordinates, scores keyed by gallery identity, a view_shot number and a comparable pose category. Include keypoints and visibility in geometry when boxes overlap. An unknown pose cannot confirm a change. Each link is a three-element array containing consecutive source and target IDs and a boolean indicating whether the predicted link passed motion checks. Compute links without identity labels. Truth is a separate map of observation IDs to identity strings.

Single and pooled predictions require physical separation and a sufficient difference from the best competing solution, including abstention. Scores just below threshold still compete. Pooling uses at most three adjacent, unambiguous observations from one shot. The switch counter uses unique labelled subjects in consecutive frames. The linked counter only counts switches across predicted links. Open-set testing drops each reference identity from all frames of that scene, recomputes votes and assignments and scores only the affected queries. An already missing reference is reported separately. Neither experiment writes membership.

For an encoder sensitivity check on a dedicated inference thread call `encoder.audit_batch(samples, replacements={1: alternative}, gallery=references, threshold=threshold, margin=margin)`. Inputs must be prepared as for embed_prepared. An intervention replaces a single item while measuring only unchanged neighbours from its batch. Repetition and reversal controls are included. The test bypasses the feature cache and restores the torch random state between experiments. Run without other threads using the same torch RNG. Gallery rows must be normalized single-vector references. Decision changes count a different top identity or a change to or from abstention. Threshold crossings count individual scores.

## Anonymous body matches in evidence mode

When tracklet matching, body-first matching, deferred contact births and the evidence scene bonus are active, both local cosine thresholds below the weak evidence limit enable an additional gallery check. An anonymous pair with no face comparison must reach the larger of the global match threshold and `matching.hybrid.person_threshold` on its mean body score. A provisional singleton must also reach the person threshold against each original witness. Higher configured requirements still apply. The diagnostic pair reports the stronger mean as `required_body_mean` and uses the existing `body_similarity` and `weak_singleton_pair` blockers.

These checks preserve local membership if a gallery proposal fails. Rebuild the same selection to reassess old memberships. Repeated crops from one cue cannot supply additional independent votes.

## Global body matches involving contact

The global matcher checks the independent sightings in each bank before
sampling representatives. If a sighting needs corroboration and fewer than
`sapiensid.global_matching.min_support` independent sightings explicitly
clear that check, the bank depends on contact evidence. Missing review
metadata neither creates a warning nor supplies clean support.

Without a face comparison across the two banks, a contact-dependent match
must meet the higher of `sapiensid.global_matching.match_threshold` and
`sapiensid.matching.person_threshold`. This also applies when just one bank
has faces. If a flagged bank
has no independently cleared view, the weakest core comparison must
also reach the person threshold. The report uses `body_similarity` and
`body_cohesion` and records any increased `required_body_mean` and
`required_body_minimum`. Existing face, cohesion and rival checks still apply.
The guard leaves local IDs intact. Rebuild the gallery to apply it to stored
measurements. The encoder and its input contract are unchanged.

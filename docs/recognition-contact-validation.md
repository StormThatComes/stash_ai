## Validating a close-contact experiment

Run `python -m benchmarks.recognition_contact_validation ROOT` from the repository. This read-only audit requires local experiment exports. It never imports images, labels, source IDs or embeddings into the recognition database.

### Input

* ROOT/manifest.json contains scenes. Each scene has id, source, optional cast_ids shared across related recordings, control (boolean) and frames. Each frame has a unique id, pixel width and height, and two interior points A and B in percent. Existing Control and Kontrola sections count as controls. The person labels are local to the scene.
* data/reference.txt has one space-delimited line per frame, with frame ID and the left, top, right, bottom percentages for A followed by those for B. Pass a separately produced file via `--second PATH` to compare reviewer assignments. Missing second review stays null. Matching maximizes the number of owners first, then total IoU, with point containment and exclusive boxes. Ambiguity records preserve alternatives.
* data/proposals.json contains one row per frame with f (frame ID), boxes (pixel xyxy) and high (indices of primary detections).
* data/graph_base.json stores edges with a, b, ok, truth and sim (raw and mask cosines). Each target ID is its frame ID followed by A or B. Unlabelled IDs end in an underscore and index. Review high-similarity negatives even if the final group correctly rejected them.
* data/pairs_base.json stores sets for raw, mask, avg and both at 0.32, 0.360113, 0.4, 0.42, 0.46 and 0.5. Each key concatenates rule and decimal floor. Store lists good, bad and unlabelled of two IDs joined by a tilde, and counts tp and fp. Include same_raw0.360113, same_mask0.360113, sep0.360113 and mutual_mask0.03. Keep same-frame controls separate.
* data/replay_N_base.json contains members mapping observation IDs to final group IDs for N scenes. Missing targets stay in the denominator. Filenames ending in th32, th40, th42, th46 and th50 supply actual rebuilds. Omitted trials remain null. Additional witness, support, corroborate and gated exports use the same schema. Record options, settings_digest, vector, mode, detector or face_requirement, gated_face, fallback, quarantine and body_view where applicable. A policy fingerprint covers the supplied experiment conditions. Store the resolved base configuration digest to distinguish different installations.
* For order checks, provide id1 through id4 in addition to base. The other two series use corroborate_base_one_1_I and gated_base_one_I for I from 0 to 4. We compare exact labelled memberships regardless of group names, and report differences involving unlabelled members separately. Missing runs cannot pass.

### Temporal controls

Pass `--windows windows.json` to decode continuous source intervals with FFmpeg. Each entry supplies scene, video (relative to the windows file), start and end in absolute source seconds. Keep source files local. The audit decodes the video stream alone and records timestamps and checksums from two seconds before through two seconds after the marked interval. A missing phase fails validation. These are cue references for a separate annotated transition run. Decoding additional frames does not increase the labelled sample size.

### Reading results

Evaluate full targets and the subset without control scenes. Missing individuals, split individuals, impure groups, background assignments and unlabelled links are distinct counts. Report the same-frame and cross-frame negatives separately. A perfect precision count with no assignments still loses every positive pair.

The held-out comparison uses entire recordings connected by shared cast IDs. Selection maximizes training true links minus five times false links, with fewer false and unlabelled links breaking ties. All held-out losses remain visible, including zero-yield folds. The folds measure candidate edges. Only an actual final rebuild measures recovered groups. No audit changes a production threshold.

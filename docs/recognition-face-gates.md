## Face and pose gate review

Inspect displays the retained pose, loss under each stricter filter and regional failures. A profile requires measured input. Missing coordinates cannot be recovered by lowering a threshold here. Mesh failures retain the original reason, all retry preconditions and the outcome separately. Face-only matching restrictions still allow verified geometry. Recovery-only faces and disputed body owners cannot provide replacement points.

Run `python -m benchmarks.recognition_face_gates DIRECTORY` on an annotated export. Supply four JSON files, with no vectors or images.

* `obs_base.json` contains one row per target, including misses. Use key = frame + label, label, found, rej (null for admission), faces keyed by detector + decimal threshold. Each link has index, body and result (correct, rival, outside, none).
* `facequality.json` maps detector + frame + underscore + index to rejected (null for success). Unknown outcomes do not pass.
* `meshretry.json` maps failed primary measurements to reason, skip and result.
* `face_pairs.json` contains trials with key (detector), t (detection threshold), scores (a, b, same, cos). Alignment-only margins are diagnostic at every threshold. They never enter the admitted funnel.
* Optional corroborate_base_{one,two}_1_0 and gated_base_{one_0,two} JSON results carry independent replay totals (tp, fp, bad) before and after face quality filtering.

A disagreement or an absent second detector requires review. Conflict records retain both decisions even if the face failed the first gate. The body rejection refers to the labelled target.

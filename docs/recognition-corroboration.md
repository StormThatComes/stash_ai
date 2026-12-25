## Shadow review of pending local identities

Call the opt-in Python API around a cold local replay on a disposable database. Production decisions are unchanged. The audit evaluates on the coordinator even when the ordinary rebuild uses parallel planning. It needs the original images or their retained alternate vectors. A warm outer rebuild that skips body planning cannot produce a review.

```python
from stash_ai.recognition import contact_corroboration as review
from stash_ai.recognition.body_scene_jobs import planned

with review.capture(source, model=encoder_namespace) as audit:
    for _ in planned(db, selected, config):
        pass
    report = {"groups": audit.records, "second_view_calls": audit.calls}
```

The source callback receives a retained body row. Return a Views entry for its exact observation ID or None. Include every admitted peer in each frame, including unlabelled people. Build entries once per cue with `frame_views(people, rgb, encode_masked, detectors, head_error)`. Supply original detector-order people (including rejected bodies for face association), full RGB body vectors, and an encoder callback taking the index and packed mask. Supply detector-specific lists of (Detection, LVFace vector, quality decision). Missing rejection state fails face quality. Detection geometry must be owned and have three exclusive landmarks. Missing links, disputed owners and query-only faces cannot count.

A measured mask is required for the proposed endpoints. The audit reports separated, other validated and unavailable masks separately. Rivals without masks use an explicitly marked RGB fallback. The second view cache uses the model namespace, pixel, geometry and validated mask digests and is dropped on exit.

Compare the baseline, a single clean independent witness, reciprocal agreement for every independent pair in both views, and same-detector face votes before and after quality. The clean-witness variant is an independent counterfactual. Scores alone never enable a new assignment. Replaying a different policy requires a separate experiment. Count final memberships after rebuilding rather than summing candidate votes.

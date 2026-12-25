# Contact diagnostics

In Inspect use the body evidence filters `kim_only` and `kim_with_other_gates`.
Legacy observations without a recorded gate list are excluded from both filters.
The single-gate filter also includes unavailable estimators. Check the recorded
Kim status before attempting mask recovery. A pink ring in the landmark layer
marks a point supported only by another body's mask. Neither the point nor its
owner changes. A large crop without an independent partner is flagged for review
even when overlap is zero. This is a risk indicator, not proof of another person.

Compare two isolated runs with the same cue alignment, for example a masked
baseline and an unmasked **audit-only** measurement. Use one JSON object per
run mapping stable sample keys to body observation IDs. Keep the output private.

    python -m benchmarks.recognition_contact_ab a.sqlite a.json b.sqlite b.json

The output separately tracks collection, accepted anchors, assignments and pairs.
Only the supplied samples are counted. A pair means co-membership on distinct
cues of the same scene. Without labels this does not establish correctness.
Recollect a scene for new contact fields. Older decisions keep their original meaning.

# Local RF recovery and contact proofs

In all-box mode, RF mask-first may spend one existing local retry job on
a single unmatched, large enough detection when mask sharpness and KIM body
collection are enabled. The ordinary margin, ownership, crop replay and retry
budgets remain in force. No fallback fills a missing KIM measurement.

Collection failures include simultaneous caps, size, sharpness, pose, overlap
and association signals. These are measured checks, including checks that a
later query-only exception can resolve. The terminal rejection remains separate.
Local peer fractions are relative to the face and the head-to-shoulder band.
Even a small competing foreground hit retains its veto.

A shoulder-only temporal confirmation needs both independently verified sides
and stable shoulder positions. A gap over two seconds requires a higher score
and corroboration from the opposite side. A competing face still blocks.

## Following a retry to assignment

Run `python -m benchmarks.kim_retry_review report.zip` on a fragmentation export. Compare direct and peer-excluded retries by attempts, selected candidates, usable masks, measured KIM, collection and final membership. These are nested counts. A missing historical peer outcome remains unknown.

The separate KIM-only counts isolate cases where a missing body measurement was the sole collection failure. The linked subset requires an accepted face. A successful face assignment does not satisfy the body KIM gate.

## Generating a contact candidate from Sapiens2 parts

Under `pose.mask`, enable `rf_mask_first`, `rf_contact_parts`,
`rf_negative_mask.enabled` and `rf_contact_parts_candidates`. Use the adaptive
Negative Mask mode to check an already accepted RF query. All new options are
off by default. Tune Detection exposes the same settings.

A suspicious RF foreground can contain additional feet or faces even with
one detected person. Match both measured ankles to distinct foot regions
or the measured head to a face first. The interior of an unmatched region,
away from measured joints, provides a negative prompt. SAM receives the
owner's extremities and shoulders. With multiple negative prompts it may
retry with central joints. Each decode costs one shared retry job.

The candidate removes only connected portions of RF that SAM excludes and
that contain a rival point. It protects supported joints and links, cannot
grow beyond RF and must pass Negative Mask score, area, cleanup, ownership
and temporal checks. Large changes require direct SAM support for all
previously covered joints. On failure the ordinary correction path remains
available within the cue budget. The winning RF instance and prompts are
replayed without the parts model and checked against the recorded digest.
See `rf_contact_candidates` for attempts and `rf_negative.source` for selection.

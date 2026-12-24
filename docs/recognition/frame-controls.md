# Comparing two body exports

Run `python -m benchmarks.frame_controls before.zip after.zip`. Re-export both scans
to include the new fields. Frame keys derive from the scene, scan input fingerprint,
cue and time. A different input invalidates the join even if times happen to match.

Only a unique original detector rectangle on each side of the same frame can match.
A mask change, box expansion or a changed pose does not alter this key. The report
lists changes to KIM, crop, input fingerprint, foreground area and pose separately.
Missing measurements stay explicit. An unavailable pre-refinement rectangle, a
duplicate or a changed detection needs review. No raw landmarks, image hashes,
scan IDs or manual labels are used as tie breakers. The existing frozen split
evaluation keeps its strict measurement requirements.

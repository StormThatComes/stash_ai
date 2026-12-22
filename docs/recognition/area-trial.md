# Unsupported foreground trial

The 20% detection and retry threshold stays active. Export a fragmentation report
after the run. Body rows and the summary now include `unsupported_area_trial`
for this signal. The [20%, 30%) band is tested with only the single-box
query restriction lifted. Require one accepted strict matching face, one
detected person, clean mask ownership and enough independently detected pose
points. Repeat collection and anchor quality gates without face supplementation.

`would_qualify` is a shadow result. Compare these candidates with held-out
exclusions before changing live anchor admission. This trial never writes an
anchor, changes a bank or reuses a stale decision.

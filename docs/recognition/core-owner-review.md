# Final body core review

Run `python -m benchmarks.core_owner_review export.zip` or inspect
`final_body_cores` in the Builder comparison. The review joins all final face
and body owners by scene and cue, including faces attached after the local
body pass. It counts a peer once per cue. Repeated faces without local links,
repeated owners in one reviewed group and explicit exclusions prompt an
inspection of the original anchors. Check those anchors before acting on
attachments. A stable score against the same bank cannot establish ownership.
Missing evidence stays unknown. The command never writes to the catalogue.

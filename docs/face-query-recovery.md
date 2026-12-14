# Optional face recovery

Both switches under face.quality default to disabled. A change to an active
scan option requires a fresh measurement. The normal face size gate remains
the anchor floor.

- Set small_query_min_pixels to 25 for a trial with min_face_pixels at 30.
  Also check matching.face.samples.minimum.min_face_pixels. A stricter value
  there still prevents attachment. Only complete, aligned, in-box detections
  enter this path. Kim and a positive visibility floor are required. The
  final owner must have at least two independent direct face anchors.
- Set mesh_crop_retry to true for one additional mesh measurement on an
  isolated, complete face of at least 48 pixels after presence or clipping
  failure. Source coverage, landmark ownership, visibility and Kim still
  apply. Inspect uses the recorded crop scale. There is no ellipse substitution.

Compare the review counters for newly attached faces, withheld queries and
competing assignments on a fixed selection before using this on a large run.

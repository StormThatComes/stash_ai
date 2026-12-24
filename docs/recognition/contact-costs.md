# Contact model costs and labelled outcomes

Enable `execution.rebuild.profile` in the execution YAML. Set
`execution.gpu.profile_every_n_batches` to a positive sampling interval
(1 for a short diagnostic run). New run profiles expose contact_rtmo,
contact_parts, contact_sam3d and contact_fov. Each retained run in the
fragmentation ZIP has a bounded contact_profile projection when available.

Run `python -m benchmarks.contact_outcomes trial.zip --baseline baseline.zip`.
Use the same scenes, explicit positive controls and group numbering. Vary one
feature at a time. The baseline is optional. Only compare unique pre-mask
locators or unchanged observation IDs. Unknown or absent positive labels do
not establish correctness. Exclusions count separately. Old reports without
the projection cannot recover individual model costs.

- Calls count attempted forwards. Retry units are admissions, including boxes
  in batched fits. The SAM proposal decoder is separate from the model that
  supplied its prompts.
- Thread CPU time excludes work on other threads. Host time includes waits.
  SAM 3D single-pass estimator intervals can include a nested FOV call.
  Timings overlap. Do not sum them to estimate wall time.
- CUDA times cover completed sampled event intervals, including possible
  host or ONNX stream waits. They are not per-kernel counters. Device memory
  is sampled at forward boundaries and includes other processes. The PyTorch
  allocation peak is process-wide at that point. No allocator resets or
  device-wide synchronizations are introduced.
- Outcomes count directly selected Negative Mask corrections. A calibrated
  mesh counts toward both SAM 3D and FOV. This is coverage, not an estimate of
  causal effect. Rank-only changes and rejected masks receive no credit.
  Retained run costs cover entire runs, whereas labels cover exported scenes.
  A partial export or a warm rebuild is not a full scan measurement.

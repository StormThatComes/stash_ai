# Face recovery experiments

Run `python -m benchmarks.face_recovery_variants facial_recognition.yml` in a private working copy with the execution file. Keep Kim and a positive visibility floor enabled. Run recognition with the same scenes and each generated policy, using separate empty databases. Reapply the same labelled goals before exporting each fragmentation report.

The baseline keeps mesh retries and a 30 px scan and anchor floor. The mesh trial restricts successful retries to auxiliary queries with two independent original anchors. The small trial changes both query floors to 28 px while preserving the 30 px scan and anchor limits. Group observations by mesh_retry_result, mesh_retry_skip, mesh_retry_scale and small_face_query. Compare accepted owners, reference_selected, split controls and weakest face comparisons. Query-only observations must never train a bank.

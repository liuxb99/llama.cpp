# R10 closure evidence provenance

Copied from Hermes scratch (24h-pruned cache) into git-tracked evidence on 2026-12-22/23.

- probe12_census.json / probe12_c05.out: PROBE12 census output (m3 worktree probe12_test.go, PROBE_C=1/64 relative-delta probe, 64 prompts x 12 absorbed tensors). Raw Go test stdout + parsed census.
- toy_gr2_truth.json: Go-dumper ground truth (122 tensors, toy v2 GGUF) used to validate the corrected caps formula (0 mismatches/122).
- gate_r2_rerun3b.out: G-R-2 rerun #3b raw gate output (PASS: build_hash1==build_hash2=2f638278, caps_accuracy 122/122 exact).
- ga62_ab/: G-A6-2 MTP-fix A/B verification artifacts — final_restore.json (F0==final fingerprint, restored=True = rollback evidence), ab_old_driver.json (old-driver control: fp unchanged), multi_tensor_results.json + result_new.json (3/4 nextn tensors causally visible with new driver), *.bin orig/edit byte blobs, blobs.meta.

- NOTE: the 8 *.bin edit-payload blobs in ga62_ab/ are kept ON DISK but untracked per repo gitignore policy (.gitignore *.bin — source+docs only). Their byte identity is preserved via blobs.meta (pickle: orig/edited sha256 for the hnorm A/B pair) and result_new.json; the payloads are reproducible from the read-only model + recorded edit specs.

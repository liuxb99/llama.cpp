# L1 notes — defect→code-site map & implementation plan (R10, branch weightlab/r10-driver)

Base: `3b527392a` (R9 P6 orig_data_ptr evidence). Driver source: `tools/wl-driver/wl_driver.cpp`
(~1280 lines), build: `tools/wl-driver/CMakeLists.txt` (target `wl-driver`, links `llama` + `nlohmann`).
Line numbers below refer to the base commit; they shift as edits land.

## Defects → code sites

| Defect | Sev | Fix (02/r10-defects.json) | Code site(s) in wl_driver.cpp | Gates |
|---|---|---|---|---|
| WL9-01 | P0 | Classify buffers via ggml API (`ggml_backend_buffer_get_usage`==WEIGHTS, `ggml_backend_buffer_is_host`, buft vs `ggml_backend_cpu_buffer_type()`) into HOST_MMAP/HOST_PLAIN/HOST_EXTRA/DEVICE; refuse HOST_EXTRA reads & partial writes; default `--edit-profile cpu-safe` (use_extra_bufts=false) | `struct WeightInfo` L166, `struct Discovery` classify-by-name L179-228 (string match "CPU_Mapped"/"CPU_REPACK"), `op_weights_read` L441, guard L~500-527, `op_weights_apply` L555, main arg parse L1100-1127, model load L1142-1170 | G-A1-1,2,3,5 |
| WL9-05 | P0 | `ensure_private_copy` only for HOST_MMAP; DEVICE via `ggml_backend_tensor_set` + `llama_synchronize`, never swap `t->data`; malloc failure → error, write nothing | `ensure_private_copy` L534-560, `op_weights_apply` L555, `op_weights_apply_full` L694 | G-A1-6 |
| WL9-07 | P1 | Discovery keeps only GGUF tensor names ∩ usage==WEIGHTS; no graph activations; caps set == GGUF set (912 on real model); activation-name write → `unknown_tensor` | `cb_eval_scan` L230, `struct Discovery` L179-228, caps file_only path L395-425, apply lookup L~560-600 | G-A1-2 |
| WL9-16 | P2 | `apply_full` gets same guards as apply: base sha, block alignment, exact length, transactional rollback | `op_weights_apply_full` L694-748, guard_extent L~490-527 | G-A1-4 |
| WL9-18 | P2 | Free private copy + restore mmap ptr when dirty_extents hits 0; `--private-budget-mib`; over budget → apply error | `ensure_private_copy` L534, `struct WlxExtent` L319, apply commit/rollback L~600-690, Driver struct L245 | G-A7-3 (L4) but plumbing here |
| WL9-21 | P2 | `build_hash` = fork git sha + build flags (not __DATE__/__TIME__); caps reports actual repack/moe_cache/profile | build_hash L1137 (`__DATE__ __TIME__`), caps `repack=false` L424 hard-coded, `moe_cache_mib=0` L425, `schema_version` L421, CMakeLists (embed git sha + flags) | G-R-2 |
| WL9-22 | P3 | `kv_tokens = p >= 0 ? p+1 : 0` | `op_engine_status` L841 (`(mem && p > 0) ? p+1 : 0`) | G-A1-7 |

## Protocol v2 (01 §5) — additive, R9-compatible until L5 switches

- `weights.caps`: per-tensor `buffer_class`, `buft_name`; top-level `profile`, `extra_bufts`, `fork_commit`;
  actual `repack`, `moe_cache_mib` (WL9-21).
- `weights.read`: HOST_EXTRA → `{ok:false, error:"buffer_class_extra"}`.
- `weights.apply`: dispatch by BufferClass; `dry_run` = guards only.
- `weights.apply_full`: same guards + transaction as apply (WL9-16).
- `engine.baseline.save`: save full baseline logits → `baseline_id` (A3 driver side).
- `engine.infer`: + `baseline_id`, `teacher_tokens`; per-step `linf_delta`, `l2_delta`, `kl_vs_baseline`, NaN/Inf counts.
- `engine.status`: + process memory self-report (Windows `GetProcessMemoryInfo`: PrivateUsage/WorkingSetSize),
  private-copy ledger, kv_tokens fix.

## Platform plan (01 §2.1, A9)

- ODA (this host): CPU build `build-r10/`, CUDA build `build-r10-cuda/` (background, ~20-40 min);
  flags aligned to `llama-wl-r9-b/build-r9b-cuda/CMakeCache.txt` conventions (LLAMA_BUILD_TESTS=OFF etc.).
  Repack leg covered on ODA via `--edit-profile extra-whole` (GGML_CPU_REPACK=ON) — AMX-arch legs
  stay marked "Claude M5 acceptance" in evidence (steer 2026-12-21 19:12).
- MAC (Tailscale 100.82.174.58) / AND (adb): UNREACHABLE now → scripts + evidence legs
  `NOT_VERIFIED_REMOTE`, never block. Mac guard (Strata 8080, nice 10, ≤4 threads, no port bind) per §2.1.
- `drvfuzz`: separate portable executable (tools/wl-driver/drvfuzz.cpp) that spawns wl-driver and
  drives random valid+invalid ops (G-A1-1: 10,000 ops, profiles cpu-safe & extra-whole, crashes==0,
  every invalid op → {ok:false,error}).
- Build scripts: `weightlab/r10/scripts/build_oda_cpu.sh`, `build_oda_cuda.sh`, `build_mac.sh`,
  `build_android.sh` (each records commit+flags → build_hash).

## Evidence conventions

- Per gate: `weightlab/r10/evidence-l1/<GATEID>/evidence_bundle.json` + `required_tests.txt` + raw records.
  Schema: `contracts/evidence_bundle.schema.json` (wsl-r10 repo). Raw >1MB → `D:/AI-llama-cpp/r10-evidence-raw/l1/`.
- bundle_id = first 16 hex of sha256 over canonical JSON of all other fields; repo.tree_clean=true required.
- No `claude-r9-hidden/`-prefixed seeds in own tests.

## Edit workflow

Source edits via ONE (`D:/AI-llama-cpp/one/one.exe code replace|edit|patch --expect-sha ...`);
on test failure `one code rollback`. Fallback to direct edits if ONE blocks >15 min (note in commit msg).
Commit+push to fork `weightlab/r10-driver` after every verifiable stage.
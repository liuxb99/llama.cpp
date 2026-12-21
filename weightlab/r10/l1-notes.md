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

## API findings (2026-12-21, verified against fork source)

### BufferClass classification (WL9-01)
- `ggml_backend_buffer_get_usage(buf)` → enum; weight buffers carry `GGML_BACKEND_BUFFER_USAGE_WEIGHTS`
  (set at `src/llama-model.cpp:297`). usage != WEIGHTS ⇒ not a weight ⇒ discovery drop (WL9-07).
- `ggml_backend_buffer_is_host(buf)` → bool.
- buft identity: `ggml_backend_buffer_get_type(buf)` compared against `ggml_backend_cpu_buffer_type()`.
- Confirmed buft names: `CPU` (ggml-cpu.cpp:64), `CPU_Mapped` (mmap path, ggml-backend.cpp:3048,
  created via `ggml_backend_cpu_buffer_from_ptr_type`), `CPU_REPACK` (extra buft, repack.cpp:5204).
- Decision table:
  | condition | class | write policy |
  |---|---|---|
  | !is_host | DEVICE | tensor_set + `llama_synchronize`, never swap `t->data` (WL9-05) |
  | host && buft==cpu && name contains "Mapped" | HOST_MMAP | private copy via `ggml_aligned_malloc` (existing path) |
  | host && buft==cpu (plain) | HOST_PLAIN | direct `ggml_backend_tensor_set` |
  | host && buft!=cpu (extra, e.g. CPU_REPACK) | HOST_EXTRA | whole-tensor only; partial write → error `buffer_class_extra` |
- Repack semantics: whole-tensor write on a repack buft triggers the repack transform; partial writes
  assert (ggml-backend.cpp:1590-1660) ⇒ class guard MUST run before `tensor_set`.
- `use_extra_bufts` (`include/llama.h`, llama_model_params): false under `--edit-profile cpu-safe`
  (default) ⇒ no CPU_REPACK bufts exist ⇒ every host tensor is HOST_MMAP/HOST_PLAIN.

### Discovery-v2 (WL9-07)
- GGUF manifest (no_alloc): `gguf_init_from_file(path, {no_alloc=true})`, `gguf_get_n_tensors`,
  `gguf_get_tensor_name/size/offset` (offset already includes data offset — gguf.cpp), `gguf_get_data_offset`.
- Filter: keep graph-leaf tensors whose name ∈ GGUF set AND buffer usage==WEIGHTS. Graph activation
  names (e.g. `ffn_moe_logits-0` seen during cb_eval warmup) excluded ⇒ writes to them → `unknown_tensor`.
- caps set then equals GGUF ∩ weights (912 on real model expected; toy set checked at gate run).

### kv_tokens (WL9-22)
- `llama_memory_seq_pos_max(mem, 0)` returns -1 when `mem==NULL` (llama-context.cpp:5006).
- Current bug: `(mem && p > 0) ? p+1 : 0` — after 1 decoded token p==0 ⇒ reports 0. Fix: `p >= 0 ? p+1 : 0`.
- G-A1-7: decode exactly 1 token ⇒ `kv_tokens == 1`.

### build_hash / caps truth (WL9-21)
- Build scripts already pass `-DWL_DRIVER_GIT_SHA=<commit>`; CMakeLists must add
  `target_compile_definitions(wl-driver PRIVATE WL_DRIVER_GIT_SHA="${WL_DRIVER_GIT_SHA}")`.
- build_hash = sha256(git_sha + flags string); drop `__DATE__/__TIME__` (non-deterministic, G-R-2).
- caps must report ACTUAL: `repack` (extra bufts in use at runtime), `moe_cache_mib` (`cparams.moe_cache_size`,
  currently hardcoded 0), `profile` + `extra_bufts` + `fork_commit`.

### Private copy + memory self-report (WL9-05/18, G-A3-5)
- `ggml_aligned_malloc/free` (ggml-impl.h, C linkage) — HOST_MMAP only. BUG: `op_weights_apply`
  currently ignores `ensure_private_copy` return ⇒ malloc failure writes partial data. Fix: check rc,
  on failure return `private_copy_alloc_failed`, write nothing.
- Budget: `--private-budget-mib`; ledger = Σ priv sizes; over budget → apply error before any write.
- Self-report: Windows `GetProcessMemoryInfo` (psapi.h) → PrivateUsage/WorkingSetSize in engine.status;
  Go side cross-validates with OS tool (G-A3-5, 5% tolerance).

### ONE tool notes
- `one code replace --help` → "flag: help requested"; use `one help code <sub>` for subcommand help.
- C++ edits: `code edit --symbol` is heuristic line-scan (Go-only AST) ⇒ use `code replace`/`patch`
  with `--expect-sha` for wl_driver.cpp. No blocking gaps found so far.

## Progress log

### chunk-1 (commit a70d7affb, pushed)
- Landed via ONE `code replace` (15 SHA-chained transactions, 1 anchor mismatch on `§` fixed inline):
  - BufferClass enum {HOST_MMAP, HOST_PLAIN, HOST_EXTRA, DEVICE} + `classify_tensor_buffer()`
    (usage/is_host/buft-identity; CPU_Mapped buft name for mmap, base cpu buft for HOST_PLAIN).
  - WeightInfo carries buffer_class/buft_name/weights_usage; caps emits per-tensor
    `buffer_class`/`buft_name` + top-level `profile`/`extra_bufts`/`fork_commit`; `repack`
    now = actual HOST_EXTRA presence; schema_version stays 1 (v2 additive).
  - build_hash = sha256(git_sha + flags); `__DATE__/__TIME__` removed (G-R-2).
  - kv_tokens: `p >= 0 ? p+1 : 0` (WL9-22; p==0 ⇒ 1 token now reported correctly).
  - `--edit-profile cpu-safe|extra-whole|gpu` (default cpu-safe ⇒ use_extra_bufts=false);
    `mparams.use_extra_bufts` plumbed; `--moe-cache-mib` ⇒ actual cparams.moe_cache_size.
- TODO (chunk-2): ensure_private_copy rc check → `private_copy_alloc_failed` (WL9-05);
  `--private-budget-mib` ledger (G-A3-5); GetProcessMemoryInfo self-report;
  HOST_EXTRA partial-write guard → `buffer_class_extra` error (G-A1-3);
  discovery-v2 GGUF manifest filter (WL9-07); gate runs + evidence bundles.

### chunk-2 (commit 65dbc2834, pushed) — LANDED
- Landed via ONE `code replace` (16 SHA-chained transactions; C2-5 anchor mismatch
  re-applied with corrected anchor after reading actual ensure_private_copy body):
  - G-A1-3: `weights.read` refuses HOST_EXTRA tensors with `buffer_class_extra`;
    guard_extent + apply_full partial-write error renamed `repack_whole_tensor_only`
    → `buffer_class_extra`.
  - WL9-05: `ensure_private_copy` rc checked in both apply paths →
    `private_copy_alloc_failed` (no partial writes on malloc failure).
  - G-A3-5: `--private-budget-mib` CLI + `private_total_mib()` ledger; over budget
    → `private_budget_exceeded` before any write. engine.status reports
    `mem_private_bytes`/`mem_working_set_bytes` via GetProcessMemoryInfo (psapi).
  - WL9-07 discovery-v2: GGUF manifest filter (no_alloc gguf_init_from_file) —
    caps/discovery keeps only tensors with name ∈ GGUF set AND usage==WEIGHTS;
    activation names (e.g. ffn_moe_logits-0) dropped ⇒ writes → unknown_tensor.
    Verified repack/extra buffers also carry WEIGHTS usage (llama-model.cpp:2125),
    so HOST_EXTRA tensors survive the filter.
  - Honesty: engine.status `moe_cache_mib` = actual (was hard-coded 0); `repack`
    = detected from HOST_EXTRA presence (was hard-coded false).
  - CMakeLists: inner-quote fix for WL_DRIVER_* defines (previous edit lost the
    `\"` escapes through shell layers ⇒ bare-token macro ⇒ compile error at
    build_hash line); psapi added to WIN32 link libs.
- Build: CPU rebuild relaunched in background (proc_bca27bc9f996, log
  r10-evidence-raw/l1/oda_cpu_chunk2_build.log). Prior build (chunk1b) failed on
  the CMakeLists quoting bug only — all llama/ggml objects had compiled.
- TODO (chunk-3): verify chunk-2 build green; run G-A1 gates on toy.gguf
  (caps set == GGUF set, HOST_EXTRA read/write refusal, kv_tokens, activation
  unknown_tensor); CUDA rebuild; evidence bundles per contracts schema.
# WeightLab R10 Real-Effect Report — Qwen4-35B-A3B weight surgery on real GGUF inference

**Status: MATRIX COMPLETE — verdict FAIL (no variant beats baseline); G-A6-2 MTP fix VERIFIED — post-patch L4 gate: 102/114 loaded tensors causally visible, 12 functionally absorbed (PROBE12 census complete, §5e); G-A1-1 clean re-run PASS; G-R-2 PASS after gate-script formula fix — 122/122 caps exact, reproducible build hash.**
**Machine:** O87 (DESKTOP-O87PJNR), i7-13700HX, 32GB RAM, CPU-only inference (ngl=0, 8 threads).
**Branch:** `weightlab/r10-real-effect` @ liuxb99/llama.cpp. Worktree `D:/AI-llama-cpp/llama-wl-r10-effect`.

## 0. Executive summary (EN / 中文)

**EN:** On the real Qwen4-35B-A3B GGUF (read-only, COW edits only), 9 controlled single-row weight-edit variants (router / attention / shared-expert × α ∈ {0.25, 0.5, 1.0}) were run against a frozen 28/40 baseline with mechanical verifiers. **No variant beats the baseline**: best is 27/40 (net −1) at α=0.5 in all three families. The round's improvement claim is therefore **FAIL** — the methodology (closed loop, rollback proof, determinism, rescored verifiers) is validated, but this edit unit (single row 199→7 at one mid layer) is too coarse. Separately, the G-A6-2 MTP causality fix was implemented and A/B-verified: nextn weight edits are now causally visible in the inference fingerprint for 3/4 tested tensors. Next-round direction: similarity-guided expert-vector swaps (expert 76, cosine 0.851), full 8192B expert units, and MTP-targeted edits now that they are causally observable. Post-patch L4 gate re-run: 102/114 loaded tensors causally visible; the 12 unchanged tensors are byte-live but functionally absorbed (top-k/softmax saturation) — PROBE12 census in §5e.

**中文:** 在唯讀 Qwen4-35B-A3B GGUF 上（僅 COW 編輯），以 9 組受控單列權重編輯variant（router / attention / shared-expert × α ∈ {0.25, 0.5, 1.0}）對比凍結基準 28/40，全部使用機械化驗證器。**沒有任何 variant 超越基準**：最佳為 27/40（淨 −1），出現在三個家族各自的 α=0.5。因此本輪「能力提升」主張判定為 **FAIL** —— 方法論（封閉迴路、回滾證明、确定性、重評分驗證器）已驗證可用，但此編輯單位（中層單列 199→7 置換）過粗。另外，G-A6-2 MTP 因果性修復已完成並經 A/B 驗證：nextn 權重編輯现在在 4 個測試張量中的 3 個上於推理指紋中因果可见。下輪方向：相似度引導的 expert 向量置換（expert 76，cosine 0.851）、完整 8192B expert 單位，以及既然可因果觀察後針對 MTP 的編輯。修補後 L4 重跑：114 個載入張量中 102 個因果可見；其餘 12 個位元組層面存活但被函數性吸收（top-k/softmax 飽和）—— PROBE12 普查見 §5e。

## 1. Frozen baseline (directive §1 — COMPLETE)

| Item | Value |
|---|---|
| Model | qwen4-35b-a3b-abliterated-ud-iq4_xs (2 GGUF shards, read-only) |
| Shard1 SHA256 | ba74a00bd2cecd3c64af682668fc7d28175765f769c020b8026a37d998c0b50e |
| Shard2 SHA256 | 419b9385… (matches GT0 atlas; shard1 differs from atlas — flagged) |
| Driver build | 9549e74190ee81b5c75a3a5caf38bd6086348295cfaa1253fa04028fa8bd7c5d |
| Inference params | seed=1337, temperature=0.0, ngl=0, threads=8 |
| Questions | questions_40.json (40q: math 10 / code 10 / reasoning 10 / instruction 10; 20 dev + 20 test) |
| Verifier | rme_harness.py @ commit a42fd9a70 (hardened: C++ retry-once, Go import injection, case-insensitive TF, standalone-number regex) |
| **Score (authoritative)** | **28/40** — code 10/10, math 8/10, reasoning 7/10, instruction 3/10 |
| Runtime vs rescored delta | runtime 23/40 → 28/40; all 5 flips are verifier defects, NOT model gain |
| Determinism | 2 independent runs + cross-process: identical fingerprints (R1/C1/I1) |

## 2. Failure taxonomy (12 baseline failures — all generation-control, zero knowledge failures)

See FAILURE_TAXONOMY.md. Summary:
- **Class A (5):** truncated mid-reasoning — MD1/MD3 (correct math, cut before answer), RD3/RT3/RT4 (correct logic, cut before TRUE/FALSE or number token).
- **Class B (4):** meta-reasoning latency — ID1 (JSON truncated one char before `}`), ID2 (word-count loop), ID4 (format deliberation), IT2 (markdown instead of CSV).
- **Class C (3):** repetition attractor — ID3 (table then prompt-loop restart), ID5 ("mutuaq\n7" ×3+), IT5 (correct output then over-explanation). dup_lines 0.36–0.50.

Implication: candidate edits must reduce verbosity / break repetition loops without breaking the 28 passing questions.

## 3. Experiment infrastructure (directive §2 requirements — all implemented)

- **Edit engine:** driver `weights.apply_full` (COW, per-tensor); readback SHA + scope verified per group; `memory.clear` restores baseline.
- **Rollback proof:** R1 closed loop — apply 199→7 @ blk.0.ffn_gate_exps → 20q → memory.clear → 20q: **20/20 fingerprints bit-exact vs baseline** (results/rollback_r1_fast.json).
- **Alpha-mix perturbation:** F32 linear mix; Q8_0 dequant→mix(dst scale)→requant; IQ4_XS full-copy only. Reversibility validated: α=0→orig dst row, α=1→orig src row, byte-exact (results/mix_payload_validation.json, 12/12 payloads).
- **Per-group protocol:** build payload → apply_full → readback → 40q run → per-question vs frozen baseline (improved/regressed lists) → NaN/Inf scan → memory.clear → residue spot-check (MD1+ID1 fingerprints).
- **Candidate validation:** validate_candidate.py — fresh driver session per repeat, held-out 20q (questions_heldout.json, 20/20 dry-run PASS), agreement check across repeats.

## 4. R1 expert full row transplant (negative evidence — preserved per directive §6)

| Metric | Result |
|---|---|
| Baseline | 28/40 |
| Modified (blk.0.ffn_gate_exps.weight row 199→7, α=1.0) | 25/40 |
| Improved | +0 |
| Regressed | −3 (MD5, CD4, CT2) |
| Net | −3 |
| NaN/Inf/crash | none |
| Rollback consistency | PASS (20/20 bit-exact) |
| Verdict | **NEGATIVE** — full-amplitude single expert row at layer 0 too coarse; no failure class improved. Motivated graded-α mid-layer matrix. |

## 5. Matrix results (Router / Attention / Shared × α ∈ {0.25, 0.5, 1.0})

Design: single-layer mid-network edits, row 199→7.
- Router: blk.20.ffn_gate_inp.weight (F32 [2048,256], 1024B/row)
- Attention: blk.19.attn_q.weight (Q8_0, 8704B/row) — attention layers exist at blk.3,7,…,39; 19 is mid-range
- Shared: blk.20.ffn_gate_shexp.weight (Q8_0 [2048,512], 544B/row)

Per-group table (FINAL — v2/v3 rescored, authoritative; deduplicated latest rescore per group):

| Group | Baseline | Modified | Improved | Regressed | Net | NaN/Inf | Residue |
|---|---|---|---|---|---|---|---|
| attention α=0.25 | 28/40 | 25/40 | +1 (ID1) | −4 (MD5,CD4,CT2,IT3) | −3 | none | OK |
| attention α=0.5 | 28/40 | **27/40** | +1 (ID1) | −2 (CT2,RD5) | −1 | none | OK |
| attention α=1.0 | 28/40 | 26/40 | +1 (ID1) | −3 (MD5,RD5,RT1) | −2 | none | OK |
| router α=0.25 | 28/40 | 25/40 | +0 | −3 (MD5,MT1,IT4) | −3 | none | OK |
| router α=0.5 | 28/40 | **27/40** | +1 (ID1) | −2 (MD5,CD4) | −1 | none | OK |
| router α=1.0 | 28/40 | 26/40 | +2 (ID1,ID4) | −4 (MD5,MT1,CD4,CT2) | −2 | none | OK |
| shared α=0.25 | 28/40 | 23/40 | +1 (ID4) | −6 (MD5,MT1,CD4,CT2,RD2,RT1) | −5 | none | OK |
| shared α=0.5 | 28/40 | **27/40** | +1 (ID1) | −2 (MD5,CT2) | −1 | none | OK |
| shared α=1.0 | 28/40 | **27/40** | +1 (ID1) | −2 (CD4,CT2) | −1 | none | OK |

Superseded note: the pre-rescore router rows (22/24/23, nets −6/−4/−5) included CC1/CC2/CC3 compile-flake false negatives from the pre-`_tool_env()` harness; rescore v2/v3 recovered them. The table above is the final authoritative version (results/matrix_summary_v2.json).

**Matrix verdict: FAIL — no variant beats the frozen baseline 28/40.** Best = 27/40 (net −1), reached at α=0.5 in all three families (attention/router/shared) plus shared α=1.0.

Held-out baseline (unmodified): **13/20** (results/heldout_baseline.json).

Router observations (final rescored numbers):
- **Router family: −3 / −1 / −2 across α=0.25/0.5/1.0.** No α yields net improvement; α=0.5 is the gentlest point.
- ID1 improves at α=0.5 in ALL THREE families (attention/router/shared) — the JSON-truncated-one-char-before-`}` failure (Class B meta-reasoning latency) is the only consistently flippable failure, and even it is not enough to lift any family above baseline.
- MD5 regresses at 6/9 groups (and under R1 full-row α=1.0): the most edit-sensitive question — a borderline case, not a stable pass.
- Code questions (CC1/CC2/CC3, CT2, CD4) are fragile under router/shared-region edits; CC regressions in the pre-rescore run were compile-flake false negatives (recovered by rescore v2/v3), but CT2/CD4 regressions are consistent across families.
- Conclusion: single-row row-199→7 swaps at one mid layer perturb the model enough to reshuffle ID answers but damage math/code reproducibility more than they fix failures. The edit unit and source choice (fixed 199→7 pair) are the limiting factor, per §5b similarity analysis.

## 5d. G-A6-2 MTP causality fix (Track-2, 2026-12-22) — VERIFIED

Problem: `blk.N.nextn.*` weight edits were not causally visible — the driver's inference fingerprint folded only the trunk decode path, so MTP-block edits looked like no-ops regardless of correctness.

Two-pronged fix (both committed + pushed):
1. **Driver (llama-wl-r10-driver @ 9a42e04ef, fork `weightlab/r10-driver`):** MTP block decode folded into the inference fingerprint path (wl_driver.cpp). New build SHA256 5e5ab1e3…aec3a; old exe preserved as wl-driver_old.exe for A/B control.
2. **Go gate (MoE-Streaming-Slice-Runtime @ weightlab/r10-numerics):** l4gates_test.go router expert-parity FSR delta — `strings.HasSuffix(name, "ffn_gate_inp.weight")` tensors get a special delta pattern that breaks F32 router shift-invariance, making the whole-tensor FSR gate causally sensitive to router edits.

Verification results:
| Test | Old driver | New driver | Verdict |
|---|---|---|---|
| blk.40.nextn.hnorm.weight ×1.05 | fp unchanged | fp unchanged | architecturally insensitive (MTP step count 0) |
| blk.40.nextn.hc_head_up edit | fp unchanged | fp CHANGED | causally visible ✅ |
| blk.40.nextn.enorm edit | fp unchanged | fp CHANGED | causally visible ✅ |
| blk.40.nextn.hc_head_norm edit | fp unchanged | fp CHANGED | causally visible ✅ |

- 3/4 tested nextn tensors change the fingerprint with the new driver; the old driver shows no change on any ⇒ the fix is causal (A/B proven), not luck.
- hnorm insensitivity is a legitimate architectural finding: that tensor does not participate in the zero-state MTP decode path in a way that affects the output fingerprint.
- All rollbacks verified bit-exact; GGUF shard1 SHA256 unchanged after the full sequence (ba74a00b…b50e).
- Evidence: scratch ga62/final_restore.json (F0 == final fingerprint, restored=True); harness sequence is apply → infer → memory.clear (clear AFTER the run).
- Post-patch L4 G-A6-2 Go gate re-run (2026-12-22 12:22 UTC): **102/114 loaded tensors causally visible; 12 unchanged** (fixture 122 = 114 loaded + 8 file-only; earlier “114/126” double-counted applied+unchanged — corrected 2026-12-23, see R10_CLOSURE_REVIEW_ENTRY.md §3.1) → formal verdict `pass=false` (criterion `unchanged==0 && applied==len(loadedSet)`). A/B re-confirmed twice: the pre-patch runs and the 12:27 UTC old-driver control both show 30 unchanged; the MTP driver patch made 18 blk.4 tensors visible (attn_output, attn_q, attn_v, ffn_down_exps, ffn_down_shexp, ffn_gate_exps, ffn_gate_shexp, ffn_up_exps, ffn_up_shexp, hc_attn_down_inject, hc_attn_norm, hc_attn_up, hc_ffn_norm, nextn.eh_proj, nextn.enorm, nextn.hc_head_down, nextn.hc_head_norm, nextn.hc_head_up). The 12 remaining are analyzed in §5e.

### 5e. The 12 absorbed tensors — PROBE12 census (final, 2026-12-22)

PROBE_C relative-delta probe (proportional per-element delta, relC=1/64, 64 inference runs; separate `probe12_test.go` with PROBE_C env override, m3 worktree):

| Tensor | fmt | bytes | nan/inf | absDeadZone | maxAbs | meanAbs | relChangedPrompts |
|---|---|---|---|---|---|---|---|
| blk.0.ffn_gate_inp | F32 | 8192 | 0/0 | 0/2048 | 0.204 | 0.050 | **8/64** |
| blk.1.ffn_gate_inp | F32 | 8192 | 0/0 | 0/2048 | 0.220 | 0.049 | **8/64** |
| blk.2.ffn_gate_inp | F32 | 8192 | 0/0 | 0/2048 | 0.227 | 0.051 | **8/64** |
| blk.3.ffn_gate_inp | F32 | 8192 | 0/0 | 0/2048 | 0.215 | 0.050 | **8/64** |
| blk.4.ffn_gate_inp | F32 | 8192 | 0/0 | 0/2048 | 0.209 | 0.048 | 0/64 |
| blk.4.ffn_gate_inp_shexp | F32 | 1024 | 0/0 | 0/256 | 0.208 | 0.049 | 0/64 |
| blk.4.attn_k | BF16 | 32768 | 0/0 | 0/16384 | 0.281 | 0.050 | 0/64 |
| blk.4.attn_q_norm | F32 | 128 | 0/0 | 0/32 | 0.540 | 0.128 | 0/64 |
| blk.4.attn_k_norm | F32 | 128 | 0/0 | 0/32 | 0.625 | 0.161 | 0/64 |
| blk.4.hc_ffn_up | F32 | 196608 | 0/0 | 0/49152 | 0.136 | 0.025 | 0/64 |
| blk.4.hc_ffn_down_inject | BF16 | 106496 | 0/0 | 0/53248 | 0.140 | 0.025 | 0/64 |
| blk.4.nextn.hnorm | F32 | 4096 | 0/0 | 0/1024 | 0.119 | 0.026 | 0/64 |

Findings:
1. **No byte-level dead zone; extreme-value FP absorption refuted.** Every element's bytes differ after the edit (absDeadZone=0, relBytesDiffer=true on all 12), zero NaN/Inf, and value ranges are modest (maxAbs 0.119–0.625, meanAbs 0.025–0.161). The pre-probe hypothesis (toy formula-bytes produce extreme F32/BF16 values that absorb ±1.0 deltas) does not hold.
2. **Absorption is functional, not numerical.** The fingerprint is a discrete greedy-decode token sequence; sub-threshold perturbations in over-parameterized paths flip no tokens:
   - **blk.0–3 routers — alive, knife-edge:** 8/64 probe runs change under the proportional delta, but 0/64 under the gate's uniform expert-parity delta. Top-k expert selection is near-tied; the parity pattern preserves expert ordering. Selection-tie stability, not insensitivity.
   - **blk.4 router + shexp gate — saturated:** 0/64 even under the proportional delta; MTP-layer routing does not flip.
   - **attn_k / attn_q_norm / attn_k_norm:** these feed only the softmax(Q·Kᵀ) logit path, which is saturated at toy scale. Inference (consistent with `build_layer_attn`): attn_q became visible because its packed `[Q|gate]` layout means the edit also moves the sigmoid gate half, which bypasses softmax; the query half alone (cf. invisible attn_q_norm) is sub-threshold. attn_v/attn_output are linear paths → visible.
   - **hc_ffn_up / hc_ffn_down_inject:** additive hyper-connection branches absorbed by the FFN-branch gate structure; the sibling uniform-scaling tensor hc_ffn_norm is visible.
   - **nextn.hnorm:** architecturally insensitive in the zero-state MTP path (§5d A/B).
3. **Gate-criterion implication (for Claude review):** `unchanged==0` is too strict for a loaded set containing structurally redundant paths. Proposed R11 refinement: classify unchanged tensors into {byte-dead, functionally-absorbed} and gate on byte-dead==0, reporting absorbed tensors per class.

### 5b. Expert similarity analysis (directive 23029 item 3/4 — DONE)

Router blk.20.ffn_gate_inp.weight, correct expert-major indexing (gguf-py .data (256,2048), row = expert, 8192B contiguous):
- **sim(expert199, expert7) = 0.5935** — the R1/matrix swap pair was only moderately similar.
- **Best gentle-swap source: expert 76 (cosine 0.851)**; then 28 (0.719), 70 (0.703), 112 (0.682).
- Dissimilar extremes: expert 126 (0.403, largest norm 1.74).
- **All 256 expert routing vectors have near-uniform norms (mean 1.05, std 0.12)** → norm is a weak routing-frequency proxy; actual activation-frequency measurement required (driver ffn_moe_logits readback or instrumented run) before claiming functional interchangeability.
- Similarity band is narrow (0.40–0.85; most pairs 0.5–0.7): experts are broadly similar in this abliterated model — even "most similar" pair differs by 15° angular distance.
- Full data: results/expert_similarity_router.json.

### 5c. Track-2 gate notes (context, not model results)

- G-R-2 run7: FAIL — cmake compiler-test flake under load (gcc fine standalone; 6/6 attempts failed while matrix+holdout saturated RAM).
- G-R-2 rerun #1: gate-script crash — caps schema mismatch (driver protocol v2 emits `tensor`/`ne`/`dtype`/`nbytes`; gate expected different keys). Patched: key normalization + `or {}` fallback.
- G-R-2 rerun #2: FAIL — 122/122 caps mismatches. Root cause: **gate-script formula bug, not driver bytes** — expected-bytes formula `ceil(n_el/ts)*ts` computes an element count, not a byte count. Corrected formula `(dims[0]//block_elems)*type_size*prod(dims[1:])` validated 0 mismatches/122 against Go-dumper ground truth on toy GGUF; applied to `gate_r2.py` (caps_accuracy). Shape check also relaxed from strict dim-list equality to element-count equality — hc_*_norm tensors have a legitimate reshape (file `[1024]` vs driver `ne=[256,4]`; same 1024 elements, same nbytes).
- G-R-2 rerun #3b (2026-12-22): **PASS** — two consecutive clean builds (rmdir between), build_exit=0/0, build_hash1==build_hash2=2f638278…3b113; caps_accuracy 122/122 exact (names_equal=True, 0 mismatches, exact=True) after the formula fix. G-R-2 cleared.
- G-A1-1 run8: FAIL — Qwen4×cpu-safe leg died at op ~1839/10000 with 0xC0000409 (fastfail) after 673s, stderr empty. Same leg PASSED in run7. Prime suspect: memory pressure (593MB free during run).
- G-A1-1 clean re-run (post-matrix, low load): **PASS — all 4 legs** (toy cpu-safe/extra-whole + real-GGUF cpu-safe/extra-whole): 10001 ops each, 0 violations, 0 crashes; real legs 9287/9366 pass. Memory-pressure attribution accepted per §8 item 4 (clean low-load re-run verifies). Evidence: driver worktree `evidence-l1/G-A1-1/gate_result.json`.

## 6. Mechanism & transferability (directive §6 — pending first valid candidate)

Planned probes if matrix yields a candidate:
1. Layer sweep (blk.10/30 router) — is the effect layer-local or transferable?
2. Hook-bias experiments (driver `hook.set`: expert bias/disabled) — routing sensitivity without weight edits.
3. Failure-class attribution: which of Class A/B/C does the candidate flip?

If all 9 groups fail: preserve negative evidence, analyze per-group Δ and per-question fp drift, report cause hypotheses (coarse quantization blocks, layer-0 specialization, α granularity).

## 7. Reproducibility manifest

- Frozen baseline: results/baseline_freeze.json (model SHA, driver build, params, question SHA, verifier git state, env).
- Held-out baseline: results/heldout_baseline.json (fills on completion).
- All payloads + manifests: payloads/ (gitignored .bin, manifest JSON tracked).
- Per-group results: results/edit_matrix_<cat>_a<alpha>.json + results/matrix_summary.json.
- Git: every stage committed + pushed to fork, remote SHA verified (latest: df7d9e115 + subsequent).

## 8. Execution sequencing (directive 23053, 2026-12-22)

1. Finish router/attention/shared matrix without interrupting running groups (watcher on MATRIX_DONE).
2. MoE-Streaming-Slice-Runtime stays PRIVATE; Claude review via existing GitHub connector; fall back to non-sensitive extracts if unreadable.
3. No parallel high-memory gates while matrix runs (~450MB free RAM ceiling). After matrix: confirm resource release, then re-run G-R-2 run9 + G-A1-1 failed leg.
4. G-A1-1 fastfail (0xC0000409, op ~1839/10000): crash evidence preserved (transcript tail, empty stderr, exit code in gate_result.json). Memory-pressure attribution NOT accepted until a clean low-load re-run verifies — if it fastfails again, treat as a real driver bug, not OOM.
5. Expert 76/28/70 functional analysis: measured activation frequency (driver routing stats / ffn_moe_logits readback), routing logits, dequantized FFN weight differences. Cosine similarity alone is NOT accepted as interchangeability evidence.
6. Final report update + push + remote SHA verification; per-question results, resource usage, rollback evidence, next-round candidates.
7. main untouched; no new model downloads; no re-runs of passed acceptances.
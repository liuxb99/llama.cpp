# WeightLab R10 Real-Effect Report — Qwen4-35B-A3B weight surgery on real GGUF inference

**Status: IN PROGRESS** — matrix run (Router/Attention/Shared × α) executing; sections 1–4 final, section 5 fills on completion.
**Machine:** O87 (DESKTOP-O87PJNR), i7-13700HX, 32GB RAM, CPU-only inference (ngl=0, 8 threads).
**Branch:** `weightlab/r10-real-effect` @ liuxb99/llama.cpp. Worktree `D:/AI-llama-cpp/llama-wl-r10-effect`.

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

Per-group table (fills on completion):

| Group | Baseline | Modified | Improved | Regressed | Net | NaN/Inf | Residue |
|---|---|---|---|---|---|---|---|
| router α=0.25 | 28/40 | 22/40 | +0 | −6 (MD5,MT1,CC1,CC2,CC3,IT4) | −6 | none | OK |
| router α=0.5 | 28/40 | 24/40 | +1 (ID1) | −5 (MD5,CD4,CC1,CC2,CC3) | −4 | none | OK |
| router α=1.0 | 28/40 | 23/40 | +2 (ID1,ID4) | −7 (MD5,MT1,CD4,CT2,CC1,CC2,CC3) | −5 | none | OK |
| attention α=0.25 | 28/40 | _pending_ | | | | | |
| attention α=0.5 | 28/40 | _pending_ | | | | | |
| attention α=1.0 | 28/40 | _pending_ | | | | | |
| shared α=0.25 | 28/40 | _pending_ | | | | | |
| shared α=0.5 | 28/40 | _pending_ | | | | | |
| shared α=1.0 | 28/40 | _pending_ | | | | | |

Held-out baseline (unmodified): **13/20** (results/heldout_baseline.json).

Router observations (α=0.25/0.5/1.0, 1024B quarter-chunk unit):
- **Router family is uniformly negative: −6 / −4 / −5.** No α tested yields net improvement.
- Non-monotonic in a meaningful way: ID-class questions improve at higher α (ID1 at 0.5; ID1+ID4 at 1.0) while instruction-following degrades — but MD5 regresses at EVERY α (also under R1 full-row α=1.0): the most edit-sensitive question.
- CC1/CC2/CC3 (C++ code) regress at all three α — consistent, not contention flake (3/3 groups); CT2 joins at α=1.0. Code questions are fragile under router-region edits regardless of magnitude.
- CD4/MT1 flip between groups — borderline noise band.
- Conclusion so far: this router edit unit (1024B quarter-chunk, dst=199←src=7) perturbs routing enough to reshuffle ID answers but damages math/code reproducibility. Next round must use the full 8192B expert vector with similarity-guided src (expert 76, cosine 0.851) per §5b.

### 5b. Expert similarity analysis (directive 23029 item 3/4 — DONE)

Router blk.20.ffn_gate_inp.weight, correct expert-major indexing (gguf-py .data (256,2048), row = expert, 8192B contiguous):
- **sim(expert199, expert7) = 0.5935** — the R1/matrix swap pair was only moderately similar.
- **Best gentle-swap source: expert 76 (cosine 0.851)**; then 28 (0.719), 70 (0.703), 112 (0.682).
- Dissimilar extremes: expert 126 (0.403, largest norm 1.74).
- **All 256 expert routing vectors have near-uniform norms (mean 1.05, std 0.12)** → norm is a weak routing-frequency proxy; actual activation-frequency measurement required (driver ffn_moe_logits readback or instrumented run) before claiming functional interchangeability.
- Similarity band is narrow (0.40–0.85; most pairs 0.5–0.7): experts are broadly similar in this abliterated model — even "most similar" pair differs by 15° angular distance.
- Full data: results/expert_similarity_router.json.

### 5c. Track-2 gate notes (context, not model results)

- G-R-2 run7: FAIL — cmake compiler-test flake under load (gcc fine standalone; 6/6 attempts failed while matrix+holdout saturated RAM). Run8 re-queued.
- G-A1-1 run8: FAIL — Qwen4×cpu-safe leg died at op ~1839/10000 with 0xC0000409 (fastfail) after 673s, stderr empty. Same leg PASSED in run7. Prime suspect: memory pressure (593MB free during run; matrix driver + GGUFReader load concurrently). Clean re-run scheduled after matrix completes.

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
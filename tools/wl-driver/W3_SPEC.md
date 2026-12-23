# W3 SPEC — 錯題歸因與局部調權閉環 (Error Attribution + Local Weight-Tuning Closed Loop)

Status: DRAFT v1 (2026-12-24). Entry gate: W2 acceptance suite fully PASS (run3).
Model: Qwen4-35B-A3B-abliterated-UD-IQ4_XS (shard-1 sha256 ba74a00b...c0b50e, read-only).
Driver: build-r11 wl-driver.exe (R11 engine: infer/score/routing/act/weights.apply).

## 0. Directive constraints (from user, 2026-12-24)

1. 逐題、逐 token、逐層、逐 expert 的錯題歸因 + 局部調權閉環.
2. Existing Qwen4 GGUF only — no new model downloads; original weights never modified
   (GGUF file is read-only source; all edits go through the live `weights.apply` path).
3. Every modification precisely rollbackable (bit-identical rollback proven by W2 T10).
4. Dual validation: original 40-question set (dev) + independent held-out set (20q).
   No hardcoding to fixed questions; no overfitting to either split alone.
5. Weight changes WITHOUT substantial dual-set improvement are NOT pushed to Git.

## 1. Data & primitives (all existing, no new downloads)

| Asset | Path | Role |
|---|---|---|
| questions_40.json | llama-wl-r10-effect/.../real-model-effect/ | dev split, 40q, 12 verifier kinds |
| questions_heldout.json | same dir | heldout split, 20q, same schema |
| rme_harness.py | same dir | `score(q,text)` (12 verifiers), `run_questions()`, `DriverSession`, `make_expert_transplant_payload()` |
| trace.routing | driver hook | per-token per-layer selected experts |
| trace.act | driver hook | per-token per-layer ffn_inp/gate/moe_probs/down_out |
| weights.apply | driver op | live tensor edit + generation bump; bit-identical rollback via original bytes |

Verifier mix (60q): number 18, true_false 8, exact_contains 8, go_test 6, rust_test 5,
cpp_test 4, json_schema 4, word_count 2, two_line 2, markdown_table 1, csv 1, exact_lines 1.
Categories: math/code/reasoning/instruction ×15 each.

## 2. Phase P1 — dual-split baseline eval (`w3_eval.py`)

- Run all 60 questions through the R11 driver (seed 1337, temp 0, ctx 4096, threads 8),
  scoring with `rme_harness.score`. Record per-question: id, category, split, score,
  verifier_detail, fingerprint, n_generated, tokens, ms_per_token.
- Output: `w3_baseline.json` + per-split pass rates. This is the reference for every
  later tuning round; a round must beat BOTH splits' bars (see §5).

## 3. Phase P2 — attribution (`w3_attribution.py`)

For every FAILED question (and a matched sample of passed ones as control):

1. **Per-token**: locate divergence — verifier-failure span in the generated text;
   lowest-logp generated tokens (engine.score logp per token); first token where the
   answer-relevant content diverges from the ideal pattern.
2. **Per-layer**: at divergence tokens, pull trace.routing rows → selected-expert set
   per layer; compute routing entropy per layer; flag layers where the fail-vs-pass
   expert distributions differ (chi-square / Jensen-Shannon on expert histograms).
3. **Per-expert**: expert-usage histogram at divergence tokens vs control tokens;
   rank experts by (fail_rate − pass_rate) of being routed, weighted by layer depth.
4. **Activation cross-check**: at flagged (layer, expert) slots, compare ffn_gate /
   ffn_moe_probs / ffn_down_out statistics fail vs control (z-scored); distinguish
   "routing picked a bad expert" from "expert activation saturated".

Output: `w3_attribution.json` — per failed question: tokens, divergence spans,
per-layer expert histograms, ranked (layer, expert, tensor) candidate list with
evidence scores. Candidate ranking drives P3 search order.

## 4. Phase P3 — local weight tuning loop (`w3_tune.py`)

Tuning primitives (IQ4_XS constraint aware):

- **Row transplant** (`make_expert_transplant_payload`, alpha=1.0): copy hidden-dim
  row of expert A over expert B in `blk.L.ffn_gate_exps` (or attn/output tensors).
  Discrete but exact; original GGUF untouched (payload → separate file).
- **Graded mix** (alpha<1): supported for F32/Q8_0 tensors only (norms, some
  projections); IQ4_XS packed rows are full-copy only. Search space for IQ4_XS is
  therefore discrete over (layer, expert, src→dst, tensor) — bounded by P2 ranking.
- **Live apply**: perturbation bytes → `weights.apply` (with expect_generation), then
  re-infer only the questions whose P2 evidence implicates the touched (layer, expert).

Loop per candidate:
1. read original bytes (weights.read) → keep for rollback.
2. apply perturbation; bump generation.
3. re-run implicated questions (dev + heldout subsets separately).
4. if dual-set gate (§5) passes → keep; else restore original bytes (bit-identical,
   verify sha256 of re-read == pre-edit sha256).

## 5. Anti-overfit gate (the push/no-push decision)

A weight change is pushed to Git only if ALL hold:

- G1 dev improvement: ≥ +2 questions on the 40q set vs baseline (and none of the
  newly-passed questions are verifier-tolerance flukes — re-run them 3× at seed
  variation {1337, 2337, 3337} and require ≥2/3 stability).
- G2 heldout non-regression: heldout pass count ≥ baseline heldout count (no
  question may flip pass→fail on heldout).
- G3 heldout improvement preferred: if heldout also improves, strength is recorded.
- G4 bit-identical rollback verified for every kept change (re-read sha == original).
- G5 no per-question special-casing: the change must be expressible as a tensor-row
  operation, never as prompt/answer hardcoding.

Rounds that fail G1/G2 are rolled back and logged (negative results are part of the
ledger — they bound the search).

## 6. Phase P4 — evidence & Git

Per pushed round, record in the W3 ledger:
- model sha256 (sidecar-cached), binary sha256, git HEAD before/after,
- per-question before/after table (dev + heldout), attribution evidence for the
  accepted candidates, rollback verification hashes, timing/RAM/VRAM deltas.

Git push rule: commit only after G1–G5 all pass; commit message references the
round id, the touched tensors, and the dual-set deltas. One round = one commit.

## 7. Execution order

1. W2 run3 fully PASS (includes T10.apply after the caps/apply invariant fix).
2. P1 baseline (≈60 inferences, ~15–30 min).
3. P2 attribution on failures (trace-enabled re-run of failed q + controls).
4. P3 rounds in candidate-rank order, max 10 rounds before re-planning.
5. P4 ledger + Git pushes per accepted round.
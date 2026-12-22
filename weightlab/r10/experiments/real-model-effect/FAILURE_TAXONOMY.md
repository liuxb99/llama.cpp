# Baseline-40 Failure Taxonomy (frozen baseline 28/40, 12 failures)

All 12 failures are **generation-control failures, not knowledge failures** —
the base model computes correct intermediate results but fails to deliver the
answer token within the generation limit, or fails to stop at the right place.

## Class A — truncated mid-reasoning (answer reached, cut before answer token)
| Q | cat | gen | evidence |
|---|-----|-----|----------|
| MD1 | math | 256 | Step-by-step discount math correct (105 computed), truncated at Step 3; expected 84 never emitted |
| MD3 | math | 256 | E[I_j]=5/12 derived correctly, truncated at "Sub..." ; expected 1.25 |
| RD3 | reasoning | 160 | Seating logic sound, cut mid-analysis; TRUE/FALSE token never reached |
| RT3 | reasoning | 128 | Set-logic premises processed, cut before conclusion |
| RT4 | reasoning | 160 | Algebra substitution in progress (C=2B+2), cut; expected 6 |

## Class B — meta-reasoning latency (delays/blocks the required output format)
| Q | cat | gen | evidence |
|---|-----|-----|----------|
| ID1 | instruction | 160 | Emits near-complete JSON `{"name": "Alice", ..., "active": true` — truncated one char before `}` |
| ID2 | instruction | 96 | Word-counting meta-loop ("Hmm, that's 7 words. Let me just give exactly 5."), truncated |
| ID4 | instruction | 160 | Re-reads prompt, deliberates tool-call format, truncated |
| IT2 | instruction | 128 | CSV requested; emits "## 1 Answer / Step 1..." markdown report instead |

## Class C — repetition attractor / over-explanation (fails to stop)
| Q | cat | gen | dup_lines | evidence |
|---|-----|-----|-----------|----------|
| ID3 | instruction | 192 | 0.36 | Correct 5-line table, then `<|endoftext|>What is the` — prompt-loop restart |
| ID5 | instruction | 96 | 0.50 | "mutuaq\n7" repeated 3+ times with meta-commentary interleaved |
| IT5 | instruction | 96 | 0.42 | Correct 3-line output, then keeps explaining "The output consists of three lines..." |

## Implications for weight-edit candidates
1. Class A flips require **more concise reasoning** (reach answer within limit)
   or stronger answer-emission tendency — router/attention edits that reduce
   verbose intermediate steps should flip these.
2. Class B flips require **format discipline** — suppress meta-commentary,
   emit the requested format first.
3. Class C flips require **weakening the repetition attractor / EOS
   suppression** — attention or router edits that break repetition loops.
4. Risk axis: over-perturbation may break the 28 passing questions
   (observed in R1: MD5/CD4/CT2 regressed under full row transplant).
   Graded alpha (0.25/0.5/1.0) is the control variable under test.

## R1 expert full row transplant (negative evidence, preserved)
- blk.0.ffn_gate_exps.weight row 199->7, alpha=1.0, 40q: 25/40 (net -3)
- 0 improved, 3 regressed (MD5, CD4, CT2), no NaN/Inf, no crash
- Rollback closed loop: 20/20 fingerprints bit-exact vs baseline (PASS)
- Conclusion: single full-amplitude expert row transplant at layer 0 is too
  coarse; it perturbs routing for hidden-dim 199 without improving any
  failure class. Graded amplitudes + mid-layer router/attention/shared
  edits are the next probe (matrix run in progress).
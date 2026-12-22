# R10 REAL-MODEL-EFFECT Experiment

**Question:** Can WeightLab's localized weight modifications *actually improve*
Qwen4-35B-A3B's reasoning, math, code, and instruction-following capability —
not just prove that weights can be modified?

**Verdict criterion (user directive, message_id 22748):** the final judgment is
whether the model's capability genuinely improves after modification. If no
improvement, report FAIL honestly — no cherry-picking.

## Setup

| Item | Value |
|---|---|
| Model | `D:/GGUF/Qwen4-35B-A3B-UD-IQ4_XS/Qwen4-35B-A3B-abliterated-UD-IQ4_XS-00001-of-00002.gguf` (2 shards, IQ4_XS, read-only) |
| Shard-1 SHA256 | `ba74a00bd2cecd3c64af682668fc7d28175765f769c020b8026a37d998c0b50e` |
| Driver | `D:/AI-llama-cpp/llama-wl-r10-driver/build-r10/bin/wl-driver.exe` (R10, release_private_copies + edit-surface guards, commit 037731b9e lineage) |
| Edit path | `weights.apply_full` byte-level expert transplant (L6-verified: cpu-safe profile allows `blk.N.ffn_gate_exps.weight`) |
| Inference | CPU-only (`-ngl 0`), ctx 4096, threads 8, seed 1337, temperature 0.0 (greedy → deterministic) |
| Original GGUF | Never modified. Edits are payload files applied via apply_full; `memory.clear` releases COW copies (probe14 v3 PASS). |

## Protocol (hard-won constraints)

1. Driver stderr must be drained on a thread (pipe deadlock otherwise — probe12).
2. Consume the `{"event":"ready",...}` stdout line before sending ops (probe14 v3).
3. One controlled variable per edit: single expert byte-block copied from donor to
   recipient layer; record tensor/layer/expert/method/magnitude/diff + SHA256.
4. Scoring is objective — never model self-evaluation:
   - math: numeric match with tolerance (extracted from response)
   - reasoning: first TRUE/FALSE token
   - code: extracted Go code compiled + hidden `go test` run (objective pass/fail)
   - instruction: JSON parsed + schema/range/enum checks
5. Baseline first (all questions, unmodified model), then edit legs, then
   rollback leg (bit-exact fingerprint restoration check).

## Phases

- `baseline` — 5 pilot questions (M1, M2 math; R1 reasoning; C1 Go bug-fix; I1 JSON schema).
- `edit` — expert transplant (default: blk.0 ffn_gate_exps expert 199 → expert 7),
  re-run all questions.
- `rollback` — `memory.clear` (releases COW), re-run all, verify fingerprints
  match baseline bit-exact.

## Files

- `questions_pilot.json` — pilot question bank + verifiers
- `rme_harness.py` — driver session, verifiers, gguf surgery, phases
- `results/` — per-phase JSON (raw prompts, responses, scores, fingerprints, timings)
- `payloads/` — edit payload files + SHA256 records
- `baseline_run.out` / `edit_run.out` / `rollback_run.out` — raw run logs

## Status

- [x] Worktree created (`weightlab/r10-real-effect` @ 46cd8a990 lineage)
- [x] Harness + pilot bank written
- [ ] Baseline run
- [ ] Edit run
- [ ] Rollback run
- [ ] Full 40-question expansion (4 categories × 10, dev/test split)
- [ ] Report (bilingual) + push + remote SHA verify
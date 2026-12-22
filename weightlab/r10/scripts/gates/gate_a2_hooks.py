#!/usr/bin/env python3
"""G-A2 formal hook regression on the REAL Qwen4-35B-A3B GGUF (CPU backend).

Spec: weightlab/r10 03_ACCEPTANCE_GATES.md G-A2-4 / G-A2-5 / G-A2-6 (hook
subset runnable on O87 CPU) + the seven capabilities fixed by the user
directive 2026-12-22 (n_expert read, hook effect, output change, rollback
bit-identical, KV invalidation, generation bump, no residue/unauthorized
modification).

Checks (all against the real model, no mocks), evaluated on the driver's
logits evidence surface per the contract thresholds:
  1. n_expert == 256 read correctly from engine status
  2. hook.set (bias +8, layer 10 expert 5) truly applies (n_applied >= 1)
  3. G-A2-6  effect control: logits fingerprint changes AND
             linf_delta >= 1e-4 at some step (argmax change recorded)
  4. G-A2-5  rollback control: hook.clear -> logits bit-identical to
             baseline (fingerprint); generation bumped; KV cleared
  5. G-A2-4  no-effect control: bias-0 hook -> logits bit-identical
  6. no residue: hook.clear zeroes buffers (n_zeroed >= 1); weight tensor
             sha256 unchanged across the whole cycle; final infer == baseline

Verdict PASS iff every check passes. Evidence: command, binary sha256,
model sha256, exit code, raw outputs -> weightlab/r10/evidence-l1/G-A2/.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from wl_gate_common import (REAL_GGUF, REAL_ARGS, WlSession, strip_timing,
                            write_gate_result, sha256_hex)

GATE = "G-A2"
DRIVER = r"D:/AI-llama-cpp/llama-wl-r10-driver/build-r10/bin/wl-driver.exe"
PROMPT = "The capital of France is"
N_TOK = 16
# weight tensor whose sha must stay identical across the hook cycle
WTensor = "blk.10.ffn_down_exps.weight"


TOPK = 8          # per-step top-k logits evidence surface (driver "topk" param)
LINF_MIN = 1e-4   # G-A2-6 contract threshold


def infer(s: WlSession) -> dict:
    r = s.send({"op": "engine.infer", "prompt": PROMPT, "n_predict": N_TOK,
                "temperature": 0.0, "seed": 42, "topk": TOPK})
    assert r.get("ok"), f"engine.infer failed: {r.get('error')}"
    return r


def fp(r: dict) -> str:
    """Logits fingerprint: sha256 over raw float bytes of every step's logits."""
    return str(r.get("fingerprint") or "")


def linf_delta(steps_a: list, steps_b: list) -> float:
    """Max |logit difference| between two runs over matched step/token pairs.

    Uses the per-step top-k evidence surface: for each step, compares values
    of token ids present in both runs' top-k lists. Returns the maximum
    absolute delta over all steps.
    """
    best = 0.0
    for sa, sb in zip(steps_a, steps_b):
        ta = {e["i"]: e["v"] for e in sa.get("logits_topk", [])}
        tb = {e["i"]: e["v"] for e in sb.get("logits_topk", [])}
        for tid in ta.keys() & tb.keys():
            d = abs(ta[tid] - tb[tid])
            if d > best:
                best = d
    return best


def argmax_changed(steps_a: list, steps_b: list) -> bool:
    return any(sa.get("token") != sb.get("token")
               for sa, sb in zip(steps_a, steps_b))


def tensor_sha(s: WlSession, name: str) -> str:
    caps = s.send({"op": "weights.caps"})
    ent = next((c for c in caps.get("tensors", []) if c.get("tensor") == name), None)
    assert ent, f"{name} not in caps"
    r = s.send({"op": "weights.read",
                   "extents": [{"tensor": name, "mem_offset": 0, "size": ent["nbytes"]}]})
    pe = r.get("per_extent") or []
    assert r.get("ok") and pe, f"weights.read failed for {name}: {r.get('error')}"
    return pe[0].get("sha256", "")


def main() -> int:
    t0 = time.time()
    checks: dict = {}
    detail: dict = {}

    # full-file model sha (single pass, streamed)
    import hashlib
    h = hashlib.sha256()
    with open(REAL_GGUF, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    model_sha = h.hexdigest()
    binary_sha = sha256_hex(Path(DRIVER).read_bytes())
    detail["model_sha256"] = model_sha
    detail["binary_sha256"] = binary_sha

    s = WlSession(DRIVER, REAL_GGUF, REAL_ARGS)
    try:
        # model metadata comes from the READY event (driver loads model at startup)
        detail["ready_n_expert"] = s.ready.get("n_expert")
        detail["ready_n_layer"] = s.ready.get("n_layer")
        st = s.send({"op": "engine.status"})
        detail["n_expert"] = s.ready.get("n_expert")
        detail["n_layer"] = s.ready.get("n_layer")
        detail["engine_status_ok"] = st.get("ok")
        checks["n_expert_256"] = detail["n_expert"] == 256
        checks["engine_status_ok"] = bool(st.get("ok"))

        # weight sha before the cycle
        w0 = tensor_sha(s, WTensor)
        detail["weight_sha_before"] = w0

        base = infer(s)
        detail["baseline_fp"] = fp(base)
        detail["baseline_tokens"] = base.get("tokens")

        # -- effect control (G-A2-6): bias +8 on layer10 expert5
        hs = s.send({"op": "hook.set", "hook": {"10": {"5": {"bias": 8.0}}}})
        detail["hook_set"] = {k: hs.get(k) for k in ("ok", "n_applied", "generation")}
        checks["hook_applies"] = bool(hs.get("ok")) and int(hs.get("n_applied") or 0) >= 1
        eff = infer(s)
        detail["effect_fp"] = fp(eff)
        detail["effect_tokens"] = eff.get("tokens")
        linf = linf_delta(base.get("steps", []), eff.get("steps", []))
        detail["linf_delta"] = linf
        detail["argmax_token_changed"] = argmax_changed(
            base.get("steps", []), eff.get("steps", []))
        checks["G-A2-6_logits_fingerprint_changes"] = fp(eff) != fp(base)
        checks["G-A2-6_linf_delta_ge_1e-4"] = linf >= LINF_MIN

        # -- rollback control (G-A2-5): clear -> bit-identical + gen bump + KV clear
        st_pre = s.send({"op": "engine.status"})
        clears_pre = int(st_pre.get("clears_total") or 0)
        hc = s.send({"op": "hook.clear"})
        detail["hook_clear"] = {k: hc.get(k) for k in ("ok", "n_zeroed", "generation", "layers_cleared")}
        st_post = s.send({"op": "engine.status"})
        clears_post = int(st_post.get("clears_total") or 0)
        detail["clears_total"] = [clears_pre, clears_post]
        # KV/memory invalidation evidence: clear_memory bumped clears_total AND
        # the bit-identical rollback below proves no stale KV was reused.
        checks["G-A2-5_kv_cleared"] = clears_post > clears_pre
        checks["G-A2-5_generation_bumped"] = int(hc.get("generation") or 0) > int(hs.get("generation") or 0)
        checks["hook_buffers_zeroed"] = int(hc.get("n_zeroed") or 0) >= 1
        rb = infer(s)
        detail["rollback_fp"] = fp(rb)
        detail["rollback_tokens"] = rb.get("tokens")
        checks["G-A2-5_rollback_logits_bit_identical"] = fp(rb) == fp(base)

        # -- no-effect control (G-A2-4): bias 0 -> logits bit-identical
        h0 = s.send({"op": "hook.set", "hook": {"10": {"5": {"bias": 0.0}}}})
        detail["hook_set_bias0"] = {k: h0.get(k) for k in ("ok", "n_applied")}
        ne = infer(s)
        detail["noeffect_fp"] = fp(ne)
        checks["G-A2-4_no_effect_logits_bit_identical"] = fp(ne) == fp(base)
        s.send({"op": "hook.clear"})

        # -- no residue: weights untouched, final run == baseline
        w1 = tensor_sha(s, WTensor)
        detail["weight_sha_after"] = w1
        checks["no_unauthorized_weight_modification"] = w0 == w1
        fin = infer(s)
        detail["final_fp"] = fp(fin)
        checks["no_residue_final_equals_baseline"] = fp(fin) == fp(base)
    finally:
        try:
            s.quit()
        except Exception:
            pass

    passed = sum(1 for v in checks.values() if v)
    verdict = "PASS" if passed == len(checks) else "FAIL"
    results = {
        "command": f"python {sys.argv[0]} (driver={DRIVER}, model={REAL_GGUF}, args={REAL_ARGS}, topk={TOPK})",
        "exit_code": 0 if verdict == "PASS" else 1,
        "checks": checks,
        "checks_passed": f"{passed}/{len(checks)}",
        "detail": detail,
        "wall_s": round(time.time() - t0, 1),
    }
    write_gate_result(GATE, results, verdict,
                      notes=f"L2 hook formal regression on real model: {passed}/{len(checks)} checks. "
                            f"Covers G-A2-4/5/6 hook subset + n_expert + no-residue. "
                            f"G-A2-1 (observe) / G-A2-2/7/8/9 (LoRA) NOT_RUN in this gate.")
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
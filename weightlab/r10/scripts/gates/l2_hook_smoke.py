"""l2_hook_smoke.py — R10 L2 wiring smoke test (pre-gate, real model).

Proves the L2 fix end-to-end on the real Qwen4-35B-A3B GGUF (CPU backend):
  1. baseline infer (temperature=0)
  2. hook.set(layer=L, expert=E, bias=+8)  -> engine push via
     llama_model_set_expert_bias (n_applied must be >= 1)
  3. infer again -> routing changed => fingerprint/tokens differ (EFFECT)
  4. hook.clear -> touched layers zero-filled (n_zeroed >= 1)
  5. infer again -> BIT-IDENTICAL to baseline (exact rollback) + KV cleared

Not a formal G-A2 gate; it validates the L2 engine consumption that
G-A2-1/4/5/6 will formally accept. Evidence -> r10-evidence-raw/l2/.
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from wl_session import WlSession, DRIVER_CPU, REAL_GGUF  # noqa: E402

EVID = Path("D:/AI-llama-cpp/r10-evidence-raw/l2")
PROMPT = "The capital of France is"
LAYER = 10
EXPERT = 5
BIAS = 8.0          # prob-space additive bias: +8 guarantees top-k inclusion
N_PREDICT = 6


def _op(s: WlSession, **kw) -> dict:
    r = s.op(**kw)
    assert isinstance(r, dict), f"driver returned non-dict for {kw.get('op')}"
    return r


def main() -> int:
    EVID.mkdir(parents=True, exist_ok=True)
    checks: dict = {}
    detail: dict = {}
    t0 = time.time()
    s = WlSession(DRIVER_CPU, REAL_GGUF, ctx=2048, threads=8,
                  log_path=EVID / "l2_hook_smoke.jsonl", timeout_s=1200)
    try:
        detail["n_expert"] = s.ready.get("n_expert")
        detail["n_layer"] = s.ready.get("n_layer")
        detail["model"] = s.ready.get("model")

        # 1. baseline
        base = _op(s, op="engine.infer", prompt=PROMPT, n_predict=N_PREDICT,
                   temperature=0.0)
        checks["baseline_ok"] = bool(base.get("ok"))
        detail["baseline_tokens"] = base.get("tokens")
        detail["baseline_fingerprint"] = base.get("fingerprint")
        detail["baseline_generation"] = base.get("generation")

        # 2. hook.set -> engine consumption
        hs = _op(s, op="hook.set", hook={str(LAYER): {str(EXPERT): {
            "bias": BIAS, "disabled": False}}})
        checks["hook_set_ok"] = bool(hs.get("ok"))
        checks["n_applied"] = int(hs.get("n_applied", 0))
        detail["hook_set"] = {k: v for k, v in hs.items() if k != "ok"}

        # 3. hooked infer -> effect
        hooked = _op(s, op="engine.infer", prompt=PROMPT, n_predict=N_PREDICT,
                     temperature=0.0)
        checks["hooked_ok"] = bool(hooked.get("ok"))
        detail["hooked_tokens"] = hooked.get("tokens")
        detail["hooked_fingerprint"] = hooked.get("fingerprint")
        checks["effect_output_differs"] = (
            hooked.get("fingerprint") != base.get("fingerprint")
            or hooked.get("tokens") != base.get("tokens"))

        # 4. hook.clear -> zero-fill
        hc = _op(s, op="hook.clear")
        checks["hook_clear_ok"] = bool(hc.get("ok"))
        checks["n_zeroed"] = int(hc.get("n_zeroed", 0))
        detail["hook_clear"] = {k: v for k, v in hc.items() if k != "ok"}

        # 5. rollback infer -> bit-identical
        cleared = _op(s, op="engine.infer", prompt=PROMPT, n_predict=N_PREDICT,
                      temperature=0.0)
        checks["cleared_ok"] = bool(cleared.get("ok"))
        detail["cleared_tokens"] = cleared.get("tokens")
        detail["cleared_fingerprint"] = cleared.get("fingerprint")
        checks["rollback_bit_identical"] = (
            cleared.get("fingerprint") == base.get("fingerprint")
            and cleared.get("tokens") == base.get("tokens"))
        # Empty KV reports seq_pos_max = -1 (LLAMA_POS_NONE); some backends may
        # report 0. Either means "KV was clean before this infer".
        checks["kv_cleared_before"] = int(cleared.get("kv_before", -2)) in (-1, 0)
        detail["kv_before"] = cleared.get("kv_before")
        detail["kv_after"] = cleared.get("kv_after")
        detail["generation"] = cleared.get("generation")
        checks["generation_bumped"] = (
            int(cleared.get("generation", 0))
            > int(base.get("generation", 0)))
    finally:
        s.quit()

    ok = all(checks.get(k) is True or
             (isinstance(checks.get(k), int) and checks.get(k, 0) >= 1)
             for k in ("baseline_ok", "hook_set_ok", "n_applied",
                       "hooked_ok", "effect_output_differs",
                       "hook_clear_ok", "n_zeroed", "cleared_ok",
                       "rollback_bit_identical", "kv_cleared_before",
                       "generation_bumped"))
    report = {
        "test": "l2_hook_smoke",
        "verdict": "PASS" if ok else "FAIL",
        "checks": checks,
        "detail": detail,
        "elapsed_s": round(time.time() - t0, 1),
        "prompt": PROMPT,
        "hook": {"layer": LAYER, "expert": EXPERT, "bias": BIAS},
        "note": ("L2 pre-gate smoke: hook.set consumed by engine via "
                 "llama_model_set_expert_bias; effect observed on real "
                 "model; rollback bit-identical."),
    }
    out = EVID / "l2_hook_smoke.json"
    out.write_text(json.dumps(report, indent=1))
    print(json.dumps({"verdict": report["verdict"], "checks": checks,
                      "evidence": str(out)}, indent=1))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
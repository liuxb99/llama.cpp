"""gate_a1_1.py — G-A1-1: drvfuzz 10k-op fuzz battery (spec: all caps entries,
profiles cpu-safe + extra-whole; threshold crashes==0, every invalid op returns
{ok:false,error}).

Legs (seed 1, 10000 ops each):
  L1 toy    x cpu-safe      (CPU driver)
  L2 toy    x extra-whole   (CPU driver)
  L3 real   x cpu-safe      (CPU driver, --mmap --ctx 2048 --threads 8)
  L4 real   x extra-whole   (CPU driver, same)
Real-model legs satisfy the USER DIRECTIVE (00:55): gates whose data includes
the real model are exercised with the real GGUF, not only toy fixtures.
"""
import json
import sys
import time
from pathlib import Path

from wl_gate_common import (DRIVER_CPU, REAL_ARGS, REAL_GGUF, TOY_GGUF,
                            raw_dir, run_drfuzz, write_gate_result)

GATE = "G-A1-1"
OPS = 10000


def leg_verdict(r: dict) -> dict:
    s = r["summary"] or {}
    ok = (r["exit_code"] == 0
          and s.get("crashes") == 0
          and s.get("violations") == 0
          and s.get("ops", 0) >= OPS)
    return {
        "model": Path(r["cmd"][r["cmd"].index("--model") + 1]).name,
        "profile": r["cmd"][r["cmd"].index("--profile") + 1],
        "ops": s.get("ops"), "pass": s.get("pass"), "any": s.get("any"),
        "violations": s.get("violations"), "crashes": s.get("crashes"),
        "driver_exit": s.get("exit"), "proc_exit_code": r["exit_code"],
        "elapsed_s": r["elapsed_s"], "verdict": "PASS" if ok else "FAIL",
        "dump": r["dump"], "stderr_log": r["stderr_log"],
        "transcript": r["transcript"], "stderr_tail": r["stderr_tail"],
        "summary": s,
    }


def main():
    legs = []
    for model in (TOY_GGUF, REAL_GGUF):
        for profile in ("cpu-safe", "extra-whole"):
            t0 = time.time()
            print(f"[{GATE}] leg {Path(model).stem[:30]} x {profile} ...", flush=True)
            try:
                r = run_drfuzz(model, profile, driver=DRIVER_CPU,
                               ops=OPS, seed=1, timeout_s=7200)
                lv = leg_verdict(r)
            except Exception as e:  # leg-level crash -> recorded, not swallowed
                lv = {"model": Path(model).name, "profile": profile,
                      "verdict": "FAIL", "error": repr(e)}
            lv["wall_s"] = round(time.time() - t0, 1)
            legs.append(lv)
            print(f"[{GATE}]   -> {lv['verdict']}", flush=True)

    verdict = "PASS" if all(l["verdict"] == "PASS" for l in legs) else "FAIL"
    notes = ("drvfuzz 10k-op legs on ODA (Windows, i7-13700HX); real-GGUF legs "
             "use --mmap --ctx 2048 --threads 8 per 32GB-RAM constraint. "
             "MAC/AND env legs: NOT_VERIFIED_REMOTE (no macOS/Android on this "
             "machine). AMX: hardware present (13700HX); build is "
             "GGML_NATIVE=OFF without AMX kernels — AMX dispatch not exercised, "
             "recorded honestly.")
    out = write_gate_result(GATE, {"legs": legs}, verdict, notes)
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())

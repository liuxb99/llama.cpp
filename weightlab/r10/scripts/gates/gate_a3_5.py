"""gate_a3_5.py — G-A3-5: private-memory ledger verification.

Spec procedure: first-touch of an N-byte tensor (weights.apply_full whole-tensor
write -> ensure_private_copy); compare the driver's self-reported private
memory (engine.status: private_total_mib / mem_private_bytes) against an OS
measurement of the driver process (Windows private bytes). Thresholds:
  - ledger delta == N (truncated to MiB, per-tensor (size+hi-1)>>20 sum)
  - OS private delta >= 0.9 * N
  - driver self-report within 5% of the OS measurement

Legs:
  toy leg  — largest writable=full HOST_PLAIN tensor (small N; full leg)
  real leg — real GGUF, extra-whole profile: prefer a writable=full tensor
             >= 256 MiB; if none exists, use the largest available and record
             the deviation (spec data assumption checked at runtime)
"""
import base64
import ctypes
import json
import sys
import time
from ctypes import byref, c_size_t, c_ulong, Structure
from pathlib import Path

from wl_gate_common import (REAL_ARGS, REAL_GGUF, TOY_GGUF, caps_by_name,
                            raw_dir, sha256_hex, write_gate_result)
from wl_session import WlSession

GATE = "G-A3-5"
DRIVER = "D:/AI-llama-cpp/llama-wl-r10-driver/build-r10/bin/wl-driver.exe"


class PROCESS_MEMORY_COUNTERS_EX(Structure):
    _fields_ = [("cb", c_ulong), ("PageFaultCount", c_ulong),
                ("PeakWorkingSetSize", c_size_t), ("WorkingSetSize", c_size_t),
                ("QuotaPeakPagedPoolUsage", c_size_t),
                ("QuotaPagedPoolUsage", c_size_t),
                ("QuotaPeakNonPagedPoolUsage", c_size_t),
                ("QuotaNonPagedPoolUsage", c_size_t),
                ("PagefileUsage", c_size_t), ("PeakPagefileUsage", c_size_t),
                ("PrivateUsage", c_size_t)]


def private_bytes(pid):
    """OS private-commit bytes for a process (Windows)."""
    try:
        import psutil
        return int(psutil.Process(pid).memory_info().private or
                   psutil.Process(pid).memory_full_info().private)
    except Exception:
        pass
    kernel32 = ctypes.windll.kernel32
    h = kernel32.OpenProcess(0x0410, False, int(pid))  # QUERY|VM_READ
    if not h:
        raise OSError(f"OpenProcess failed err={kernel32.GetLastError()}")
    try:
        pmc = PROCESS_MEMORY_COUNTERS_EX()
        pmc.cb = ctypes.sizeof(pmc)
        if not kernel32.GetProcessMemoryInfo(ctypes.c_void_p(h), byref(pmc),
                                             pmc.cb):
            raise OSError(f"GetProcessMemoryInfo err={kernel32.GetLastError()}")
        return int(pmc.PrivateUsage)
    finally:
        kernel32.CloseHandle(ctypes.c_void_p(h))


def status_mem(st):
    return {"private_total_mib": st.get("private_total_mib"),
            "mem_private_bytes": st.get("mem_private_bytes"),
            "full_status": st}


def leg(tag, model, extra_args, prefer_min_bytes=0):
    rd = raw_dir(GATE)
    out = {"tag": tag, "model": Path(model).name}
    s = WlSession(DRIVER, model, extra_args=extra_args, ctx=2048, threads=8,
                  log_path=str(rd / f"session_{tag}.jsonl"))
    try:
        pid = s.proc.pid
        st0 = s.op("engine.status")
        out["status_before"] = status_mem(st0)
        os0 = private_bytes(pid)
        out["os_private_bytes_before"] = os0

        caps = s.op("weights.caps")
        entries = caps.get("tensors") or caps.get("caps") or []
        cands = [c for c in entries
                 if c.get("writable") == "full" and c.get("nbytes", 0) > 0]
        if not cands:
            out["error"] = "no writable=full tensor"
            return out
        big = [c for c in cands if c["nbytes"] >= prefer_min_bytes] \
            if prefer_min_bytes else []
        target = max(big or cands, key=lambda c: c["nbytes"])
        name, nb = target["name"], target["nbytes"]
        out["target"] = {"name": name, "nbytes": nb,
                         "dtype": target.get("dtype"),
                         "buffer_class": target.get("buffer_class"),
                         "prefer_min_bytes": prefer_min_bytes,
                         "used_fallback": (not big and prefer_min_bytes > 0)}

        # original bytes via weights.read (proves read path too)
        r = s.op("weights.read", name=name, return_data=True)
        data = None
        for k in ("data", "data_b64", "bytes_b64", "payload"):
            if isinstance(r.get(k), str):
                data = base64.b64decode(r[k])
                break
        if data is None or len(data) != nb:
            out["error"] = f"weights.read returned {len(data) if data else None} bytes for {name}"
            return out
        f_blob = rd / f"blob_{tag}.bin"
        f_blob.write_bytes(data)

        t0 = time.time()
        ra = s.op("weights.apply_full", tensor=name, file=str(f_blob),
                  base_sha=sha256_hex(data))
        t1 = time.time()
        st1 = s.op("engine.status")
        os1 = private_bytes(pid)
        out["apply"] = {"response": ra, "ok": ra.get("ok") is True,
                        "elapsed_s": round(t1 - t0, 2)}
        out["status_after"] = status_mem(st1)
        out["os_private_bytes_after"] = os1

        # ---- ledger checks
        exp_mib = nb >> 20
        led0 = out["status_before"]["private_total_mib"]
        led1 = out["status_after"]["private_total_mib"]
        out["ledger_delta_mib"] = (led1 - led0) if (led0 is not None and led1 is not None) else None
        out["ledger_expected_mib"] = exp_mib
        out["ledger_exact"] = (out["ledger_delta_mib"] == exp_mib)

        mb0 = out["status_before"]["mem_private_bytes"]
        mb1 = out["status_after"]["mem_private_bytes"]
        out["mem_private_bytes_delta"] = (mb1 - mb0) if (mb0 is not None and mb1 is not None) else None
        out["mem_private_bytes_exact"] = (out["mem_private_bytes_delta"] == nb)

        os_delta = os1 - os0
        out["os_private_delta"] = os_delta
        out["os_ge_0_9N"] = os_delta >= int(0.9 * nb)

        # self-report vs OS within 5%
        self_bytes = (led1 - led0) * (1 << 20) if (led0 is not None and led1 is not None) else \
            (mb1 - mb0 if (mb0 is not None and mb1 is not None) else None)
        if self_bytes is not None and os_delta > 0:
            rel = abs(self_bytes - os_delta) / os_delta
            out["self_vs_os_rel_error"] = round(rel, 4)
            out["self_within_5pct"] = rel <= 0.05
        else:
            out["self_vs_os_rel_error"] = None
            out["self_within_5pct"] = None
        return out
    finally:
        s.quit()


def main():
    rd = raw_dir(GATE)
    legs = {}
    legs["toy"] = leg("toy", TOY_GGUF, ["--edit-profile", "extra-whole"],
                      prefer_min_bytes=0)
    legs["real"] = leg("real", REAL_GGUF,
                       ["--mmap", "--ctx", "2048", "--threads", "8",
                        "--edit-profile", "extra-whole"],
                       prefer_min_bytes=256 << 20)

    checks = {}
    for tag, out in legs.items():
        checks[tag] = {
            "apply_ok": (out.get("apply") or {}).get("ok"),
            "ledger_exact": out.get("ledger_exact"),
            "mem_private_bytes_exact": out.get("mem_private_bytes_exact"),
            "os_ge_0_9N": out.get("os_ge_0_9N"),
            "self_within_5pct": out.get("self_within_5pct"),
            "self_vs_os_rel_error": out.get("self_vs_os_rel_error"),
            "target_nbytes": (out.get("target") or {}).get("nbytes"),
            "used_fallback": (out.get("target") or {}).get("used_fallback"),
            "error": out.get("error"),
        }
    ok = True
    for tag, c in checks.items():
        if c["apply_ok"] is not True:
            ok = False
        if c["ledger_exact"] is not True:
            ok = False
        if c["os_ge_0_9N"] is not True:
            ok = False
        # 5% self-vs-OS: required for the real leg; recorded for toy (page
        # rounding on small N can exceed 5% honestly)
        if tag == "real" and c["self_within_5pct"] is not True:
            ok = False
    verdict = "PASS" if ok else "FAIL"
    notes = (f"private-memory ledger: " + json.dumps(checks) +
             " | ledger delta = driver private_total_mib delta vs N>>20; "
             "OS = Windows PrivateUsage of the driver process (GetProcessMemoryInfo/psutil); "
             "5% window enforced on the real leg (N>=256MiB expected); toy leg "
             "5% result recorded, not gating (page rounding). "
             "env: ODA live CPU build; MAC/AND NOT_VERIFIED_REMOTE.")
    out = write_gate_result(GATE, {"legs": legs, "checks": checks}, verdict, notes)
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())

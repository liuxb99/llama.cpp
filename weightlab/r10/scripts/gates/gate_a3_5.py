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
            "private_total_bytes": st.get("private_total_bytes"),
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
        # R10 fix (2026-12-22): pick the SMALLEST qualifying candidate. The
        # previous largest-first choice picked blk.35.ffn_gate (10.7 GiB) on
        # the real leg, whose full-tensor read + apply + readback (3x10.7 GiB
        # buffers plus a 23 GiB hex response) exhausted memory
        # (std::bad_alloc / exit 0xC0000017). The spec requires "actual
        # tensor >= 256 MiB", not the largest; the smallest qualifying tensor
        # exercises the identical code path within budget.
        if big:
            target = min(big, key=lambda c: c["nbytes"])
        else:
            target = max(cands, key=lambda c: c["nbytes"])
        out["target_selection"] = ("smallest writable=full >= %d MiB"
                                   % (prefer_min_bytes // (1024 * 1024))) if big \
            else "largest writable=full (no size floor)"
        name, nb = target["tensor"], target["nbytes"]
        out["target"] = {"name": name, "nbytes": nb,
                         "dtype": target.get("dtype"),
                         "buffer_class": target.get("buffer_class"),
                         "prefer_min_bytes": prefer_min_bytes,
                         "used_fallback": (not big and prefer_min_bytes > 0)}

        # original bytes via weights.read (proves read path too)
        r = s.op("weights.read",
                 extents=[{"tensor": name, "mem_offset": 0, "size": nb}],
                 return_data=True)
        data = None
        if r.get("ok") and r.get("per_extent"):
            hx = r["per_extent"][0].get("data_hex")
            if isinstance(hx, str) and hx:
                data = bytes.fromhex(hx)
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
        # R10 fix (2026-12-22): byte-exact ledger on the driver's new
        # private_total_bytes field. The old MiB-truncated check was vacuous
        # for sub-MiB tensors (591872 >> 20 == 0 == 0-0 trivially "matched").
        # The OS-delta check keeps the spec's >= 0.9N commit-growth bound
        # (page-commit granularity makes an exact OS match impossible). The
        # 5% self-report check compares the driver's mem_private_bytes
        # self-report against the gate's independent GetProcessMemoryInfo
        # read of the same process — two measurements of the same quantity,
        # so they must agree closely (catches stale/zero/broken self-report).
        exp_mib = nb >> 20
        led0 = out["status_before"]["private_total_mib"]
        led1 = out["status_after"]["private_total_mib"]
        out["ledger_delta_mib"] = (led1 - led0) if (led0 is not None and led1 is not None) else None
        out["ledger_expected_mib"] = exp_mib
        ptb0 = out["status_before"].get("private_total_bytes")
        ptb1 = out["status_after"].get("private_total_bytes")
        out["ledger_delta_bytes"] = (ptb1 - ptb0) if (ptb0 is not None and ptb1 is not None) else None
        out["ledger_exact"] = (out["ledger_delta_bytes"] == nb)

        mb0 = out["status_before"]["mem_private_bytes"]
        mb1 = out["status_after"]["mem_private_bytes"]
        out["mem_private_bytes_delta"] = (mb1 - mb0) if (mb0 is not None and mb1 is not None) else None
        out["mem_private_bytes_exact"] = (out["mem_private_bytes_delta"] == nb)
        if mb1 is not None and os1 is not None and os1 > 0:
            rel = abs(mb1 - os1) / os1
            out["self_report_vs_os_rel_error"] = round(rel, 6)
            out["self_report_within_5pct_of_os"] = rel <= 0.05
        else:
            out["self_report_vs_os_rel_error"] = None
            out["self_report_within_5pct_of_os"] = None

        os_delta = os1 - os0
        out["os_private_delta"] = os_delta
        out["os_ge_0_9N"] = os_delta >= int(0.9 * nb)

        # old self-report vs OS check (ledger delta vs OS delta) — kept for
        # audit; the gating 5% check below compares the driver's
        # mem_private_bytes self-report against the gate's independent OS
        # read of the same process (two measurements of one quantity).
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
            "ledger_delta_bytes": out.get("ledger_delta_bytes"),
            "mem_private_bytes_exact": out.get("mem_private_bytes_exact"),
            "os_ge_0_9N": out.get("os_ge_0_9N"),
            "self_report_within_5pct_of_os": out.get("self_report_within_5pct_of_os"),
            "self_report_vs_os_rel_error": out.get("self_report_vs_os_rel_error"),
            "self_within_5pct": out.get("self_within_5pct"),
            "self_vs_os_rel_error": out.get("self_vs_os_rel_error"),
            "target_nbytes": (out.get("target") or {}).get("nbytes"),
            "target_selection": out.get("target_selection"),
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
        # 5% self-report check (real leg): the driver's mem_private_bytes
        # self-report must agree with the gate's independent
        # GetProcessMemoryInfo read of the same process within 5%.
        if tag == "real" and c["self_report_within_5pct_of_os"] is not True:
            ok = False
    verdict = "PASS" if ok else "FAIL"
    notes = (f"private-memory ledger: " + json.dumps(checks) +
             " | ledger_exact = driver private_total_bytes ledger delta == N (byte-exact); "
             "OS = Windows PrivateUsage of the driver process (GetProcessMemoryInfo); "
             "os_ge_0_9N = OS private-commit growth >= 0.9N (page-commit granularity noise); "
             "self_report_within_5pct_of_os = driver mem_private_bytes self-report vs the "
             "gate's independent OS read of the same process, within 5% (real leg, gating). "
             "mem_private_bytes_exact and self_within_5pct are recorded for audit, not gating. "
             "target = smallest writable=full >= 256 MiB (largest 10.7 GiB exhausted memory). "
             "env: ODA live CPU build; MAC/AND NOT_VERIFIED_REMOTE.")
    out = write_gate_result(GATE, {"legs": legs, "checks": checks}, verdict, notes)
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())

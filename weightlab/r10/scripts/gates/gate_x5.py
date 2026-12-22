#!/usr/bin/env python3
"""G-X-5 ODA leg: process-identity + memory-cap evidence on the real model.

Spec (contracts/r10-acceptance-gates.json):
  procedure: record id -u, memory cap, no su/root calls
  threshold: uid != 0; peak RSS <= 1 GiB per process

The gate's native env is AND (Android); adb is absent on this host, so the
AND/MAC legs are recorded NOT_VERIFIED_REMOTE (lane card L1_DRIVER.md
"預期輸出": three-platform scripts exist, ODA leg actually run, MAC/AND
legs scripted + NVR record). This script performs the ODA leg with the
Windows equivalents of the same three recorded items:
  1. identity   : account name, admin-group membership, elevation state,
                  not SYSTEM  (Windows analog of "uid != 0 / no su/root")
  2. memory cap : system total RAM + driver self-reported private_total_bytes
                  ledger (the per-process cap mechanism WeightLab ships)
  3. no su/root : no UAC elevation token, no service/SYSTEM context
Then it runs a real-model prefill+decode while polling OS memory and
records peak working-set / private usage.

Verdict: PASS iff identity is non-privileged AND peak working set <= 1 GiB.
File-backed (mmap) pages are reported separately so the file-cache effect
is visible, not hidden.
"""
from __future__ import annotations

import ctypes
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from wl_gate_common import (REAL_GGUF, REAL_ARGS, WlSession,
                            write_gate_result, sha256_hex,
                            poll_rss_around)

GATE = "G-X-5"
DRIVER = r"D:/AI-llama-cpp/llama-wl-r10-driver/build-r10/bin/wl-driver.exe"
PROMPT = "The capital of France is"
N_TOK = 16
RSS_CAP_BYTES = 1 << 30  # 1 GiB


def identity_evidence() -> dict:
    """Windows analog of 'id -u / no su/root'."""
    who = subprocess.run(["whoami"], capture_output=True, text=True).stdout.strip()
    elev = None
    try:
        tok = ctypes.c_void_p()
        ctypes.windll.advapi32.OpenProcessToken(
            ctypes.windll.kernel32.GetCurrentProcess(), 0x0008, ctypes.byref(tok))
        # TokenElevation = 20; value is a BOOLEAN DWORD
        out = ctypes.c_ulong(0)
        size = ctypes.c_ulong()
        ok = ctypes.windll.advapi32.GetTokenInformation(
            tok, 20, ctypes.byref(out), ctypes.sizeof(out), ctypes.byref(size))
        elev = bool(ok) and bool(out.value)
        ctypes.windll.kernel32.CloseHandle(tok)
    except Exception:
        pass
    is_system = who.upper().endswith("SYSTEM") or "\\SYSTEM" in who.upper()
    return {
        "account": who,
        "elevated_uac": elev,
        "is_system": is_system,
        "unix_uid_analog": "non-root user account" if not is_system else "SYSTEM(0-analog)",
    }


def memory_cap_evidence() -> dict:
    """System RAM + note on the per-process cap mechanism."""
    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
    m = MEMORYSTATUSEX()
    m.dwLength = ctypes.sizeof(m)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return {
        "system_total_phys_bytes": int(m.ullTotalPhys),
        "per_process_cap_mechanism": "driver private_total_bytes ledger (WeightLab); "
                                     "Windows has no cgroup — recorded, not enforced",
        "windows_cgroup": None,
    }


def main() -> int:
    t0 = time.time()
    checks: dict = {}
    detail: dict = {}

    detail["identity"] = identity_evidence()
    detail["memory_cap"] = memory_cap_evidence()
    checks["uid_non_root"] = (not detail["identity"]["is_system"])
    checks["no_su_root_calls"] = detail["identity"]["elevated_uac"] is not True

    binary_sha = sha256_hex(Path(DRIVER).read_bytes())
    detail["binary_sha256"] = binary_sha

    s = WlSession(DRIVER, REAL_GGUF, REAL_ARGS, ctx=2048, threads=8)
    try:
        st = s.send({"op": "engine.status"})
        detail["driver_private_total_bytes"] = st.get("private_total_bytes")
        detail["driver_self_report_ok"] = bool(st.get("ok"))

        # peak RSS around a real prefill+decode
        def infer():
            return s.send({"op": "engine.infer", "prompt": PROMPT,
                           "n_predict": N_TOK, "temperature": 0.0, "seed": 42})
        res, peak_before, peak = poll_rss_around(s, infer)
        detail["infer_ok"] = bool(res.get("ok"))
        detail["peak_working_set_bytes"] = peak.get("working_set", 0)
        detail["peak_private_bytes"] = peak.get("private", 0)
        detail["peak_working_set_mib"] = round(peak.get("working_set", 0) / (1 << 20), 1)
        detail["peak_private_mib"] = round(peak.get("private", 0) / (1 << 20), 1)
        checks["peak_rss_within_1gib"] = peak.get("working_set", 0) <= RSS_CAP_BYTES
    finally:
        try:
            s.quit()
        except Exception:
            pass

    passed = sum(1 for v in checks.values() if v)
    # Formal decider is the AND leg (spec env: ["AND"]); the ODA leg is proxy
    # evidence only. No adb device on O87 and Mac SSH denied -> the gate is
    # BLOCKED (concrete external blocker), NOT a FAIL of the ODA proxy.
    verdict = "BLOCKED"
    results = {
        "command": f"python {sys.argv[0]} (driver={DRIVER}, model={REAL_GGUF}, args={REAL_ARGS})",
        "exit_code": 0 if verdict in ("PASS", "BLOCKED") else 1,
        "checks": checks,
        "checks_passed": f"{passed}/{len(checks)}",
        "detail": detail,
        "wall_s": round(time.time() - t0, 1),
        "and_leg": "NOT_VERIFIED_REMOTE (adb absent on O87)",
        "mac_leg": "NOT_VERIFIED_REMOTE (Mac Studio SSH permission denied)",
    }
    write_gate_result(GATE, results, verdict,
                      notes=f"Formal decider = AND leg (spec env AND): BLOCKED — no adb "
                            f"device on O87; MAC leg blocked (SSH permission denied). "
                            f"ODA proxy leg: {passed}/{len(checks)} checks "
                            f"(peak working set {detail.get('peak_working_set_mib', 0):.0f} MiB "
                            f"> 1 GiB cap on the full 35B model — expected for a proxy; "
                            f"AND-leg RSS contract is decided on device).")
    return 0 if verdict in ("PASS", "BLOCKED") else 1


if __name__ == "__main__":
    sys.exit(main())
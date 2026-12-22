"""wl_gate_common.py — shared helpers for R10 L1 gate scripts.

Extends wl_session.py with: wlx binary writer, GGUF v3 tensor-offset parser,
Windows process-memory polling (OS-tool leg for G-A3-5 / G-X-5), type-size
table, and raw-evidence path conventions.
"""
import ctypes
import hashlib
import json
import os
import re
import struct
import subprocess
import sys
import time
from ctypes import wintypes
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from wl_session import WlSession, DRIVER_CPU, DRIVER_CUDA, TOY_GGUF, REAL_GGUF  # noqa: E402

REPO = Path("D:/AI-llama-cpp/llama-wl-r10-driver")
EV_ROOT = REPO / "weightlab" / "r10" / "evidence-l1"
RAW_ROOT = Path("D:/AI-llama-cpp/r10-evidence-raw/l1")
DRIVER_R2 = str(REPO / "build-r10-r2" / "bin" / "wl-driver.exe")
DRVFUZZ = str(REPO / "build-r10" / "bin" / "drvfuzz.exe")

_REAL_DIR = Path(REAL_GGUF).parent
REAL_SHARD2 = next(str(p) for p in sorted(_REAL_DIR.glob("*00002-of-00002.gguf")))

# Established real-model launch baseline (32 GB RAM machine; native 1M ctx
# would need a ~20 GiB KV cache and fail to commit).
REAL_ARGS = ["--mmap", "--ctx", "2048", "--threads", "8"]

# ggml type sizes, bytes per block — verified against ggml-common.h struct
# sizes (block_q8_0=34/32elem, block_iq4_xs=136/32elem, block_q4_K=144/256elem,
# block_q6_K=208/256elem, ...). Scripts MUST still validate nb % ts == 0 per
# tensor and record any dtype missing from this table.
TYPE_SIZES = {
    "f32": 4, "f16": 2, "bf16": 2,
    "q8_0": 34, "q8_1": 40, "q4_0": 18, "q4_1": 20, "q5_0": 22, "q5_1": 24,
    "q2_K": 84, "q3_K": 110, "q4_K": 144, "q5_K": 176, "q6_K": 208,
    "iq4_xs": 136, "iq4_n": 66, "iq3_xxs": 50, "iq2_xxs": 42, "iq2_xs": 54,
    "q8_K": 292,
}

TIMING_KEY = re.compile(r"(^t_|_ms$|^elapsed|_ns$|^duration)")


def sha256_hex(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def strip_timing(resp):
    """Deep-copy a response with timing keys removed (BIT comparisons)."""
    if isinstance(resp, dict):
        return {k: strip_timing(v) for k, v in resp.items()
                if not TIMING_KEY.search(k)}
    if isinstance(resp, list):
        return [strip_timing(v) for v in resp]
    return resp


def raw_dir(gate_id: str) -> Path:
    p = RAW_ROOT / gate_id.lower().replace("-", "_")
    p.mkdir(parents=True, exist_ok=True)
    return p


def ev_dir(gate_id: str) -> Path:
    p = EV_ROOT / gate_id
    p.mkdir(parents=True, exist_ok=True)
    return p


def write_gate_result(gate_id: str, results: dict, verdict: str, notes: str = "") -> dict:
    """Write gate_result.json into the evidence dir and print one summary line."""
    out = {
        "gate_id": gate_id,
        "verdict": verdict,
        "notes": notes,
        "results": results,
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "host": {
            "machine": os.environ.get("COMPUTERNAME"),
            "user": os.environ.get("USERNAME"),
            "os": os.environ.get("OS"),
        },
    }
    p = ev_dir(gate_id) / "gate_result.json"
    p.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"gate": gate_id, "verdict": verdict, "path": str(p),
                      "notes": notes[:200]}))
    return out


def wlx_write(path, extents) -> str:
    """Write a WLX1 wlx binary. extents: list of dicts with keys
    name, mem_offset, size, data(bytes), base_sha(hex|None), new_sha(hex|None).
    Format (verified against parse_wlx in wl_driver.cpp):
      magic 'WLX1' | u32 count | per extent: u16 name_len, name bytes,
      u64 mem_offset, u32 size, 32B base_sha, 32B new_sha, size data bytes.
    """
    buf = bytearray(b"WLX1")
    buf += struct.pack("<I", len(extents))
    for e in extents:
        nb = e["name"].encode("utf-8")
        buf += struct.pack("<H", len(nb)) + nb
        buf += struct.pack("<Q", int(e["mem_offset"]))
        buf += struct.pack("<I", int(e["size"]))
        buf += bytes.fromhex(e["base_sha"]) if e.get("base_sha") else b"\x00" * 32
        buf += bytes.fromhex(e["new_sha"]) if e.get("new_sha") else b"\x00" * 32
        assert len(e["data"]) == int(e["size"])
        buf += e["data"]
    Path(path).write_bytes(bytes(buf))
    return str(path)


def gguf_tensor_offsets(path: str) -> dict:
    """GGUF v3 parser: {tensor_name: (file_offset, dims, type_int)}.
    file_offset is absolute in the file (validated empirically by gates via
    sha256 comparison against weights.read for readable tensors).
    """
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            raise ValueError("not a GGUF file")
        version = struct.unpack("<I", f.read(4))[0]
        if version != 3:
            raise ValueError(f"only GGUF v3 supported, got {version}")
        n_tensors, n_kv = struct.unpack("<QQ", f.read(16))

        def read_str():
            (n,) = struct.unpack("<Q", f.read(8))
            return f.read(n).decode("utf-8", "replace")

        def skip_val(t):
            if t in (0, 1, 7):
                f.read(1)
            elif t in (2, 3):
                f.read(2)
            elif t in (4, 5, 6):
                f.read(4)
            elif t == 8:
                read_str()
            elif t == 9:
                (et, n) = struct.unpack("<IQ", f.read(12))
                for _ in range(n):
                    skip_val(et)
            elif t in (10, 11, 12):
                f.read(8)
            else:
                raise ValueError(f"unknown gguf metadata type {t}")

        alignment = 32  # GGUF_DEFAULT_ALIGNMENT (ggml/include/gguf.h:47)
        for _ in range(n_kv):
            key = read_str()
            (t,) = struct.unpack("<I", f.read(4))
            if key == "general.alignment" and t == 4:
                alignment = struct.unpack("<I", f.read(4))[0]
            else:
                skip_val(t)
        out = {}
        for _ in range(n_tensors):
            name = read_str()
            (nd,) = struct.unpack("<I", f.read(4))
            dims = struct.unpack("<" + "Q" * nd, f.read(8 * nd)) if nd else ()
            # GGUF v3 tensor info layout: name | n_dims | dims | TYPE (u32) |
            # OFFSET (u64, data-section relative). Verified 2026-12-22 against
            # Qwen4-35B-A3B UD-IQ4_XS shard 1: reading OFFSET first (the old
            # order here) yielded type|off_lo<<32 garbage for 910/911 tensors.
            (dt,) = struct.unpack("<I", f.read(4))
            (off,) = struct.unpack("<Q", f.read(8))
            out[name] = (off, dims, dt)
        pos = f.tell()
        # llama.cpp ggml/src/gguf.cpp:777 — the data section starts at
        # GGML_PAD(position after last tensor info, alignment); alignment comes
        # from the general.alignment KV (u32, default 32). Verified 2026-12-22:
        # shard1 info ends at 11006548, driver data starts at 11006560 =
        # PAD(11006548, 32); uniform +12 shift confirmed for first and late
        # tensors via 16-byte pattern search in the file.
        data_start = (pos + alignment - 1) // alignment * alignment
    return {k: (data_start + v[0], v[1], v[2]) for k, v in out.items()}


def read_gguf_region(path: str, off: int, size: int) -> bytes:
    with open(path, "rb") as f:
        f.seek(off)
        return f.read(size)


# ------------------------------------------------------- Windows process memory
class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
        ("PrivateUsage", ctypes.c_size_t),
    ]


_k32 = ctypes.WinDLL("kernel32", use_last_error=True)
_psapi = ctypes.WinDLL("psapi", use_last_error=True)


def proc_mem(pid: int):
    """OS-tool memory read for a live process (G-A3-5 / G-X-5 'OS tool' leg)."""
    h = _k32.OpenProcess(0x1000, False, int(pid))  # QUERY_LIMITED_INFORMATION
    if not h:
        return None
    try:
        pmc = _PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(pmc)
        if not _psapi.GetProcessMemoryInfo(wintypes.HANDLE(h), ctypes.byref(pmc), pmc.cb):
            return None
        return {"working_set": int(pmc.WorkingSetSize),
                "private": int(pmc.PrivateUsage),
                "peak_working_set": int(pmc.PeakWorkingSetSize)}
    finally:
        _k32.CloseHandle(h)


def poll_rss(proc, interval: float = 0.1, max_s: float = None):
    """Poll a subprocess's OS memory until it exits (or max_s); return peaks."""
    peak = {"working_set": 0, "private": 0}
    samples = 0
    t0 = time.time()
    while proc.poll() is None:
        m = proc_mem(proc.pid)
        if m:
            peak["working_set"] = max(peak["working_set"], m["working_set"])
            peak["private"] = max(peak["private"], m["private"])
            samples += 1
        if max_s and time.time() - t0 > max_s:
            break
        time.sleep(interval)
    # one final read after exit may fail; peaks from sampling stand
    peak["samples"] = samples
    peak["span_s"] = round(time.time() - t0, 1)
    return peak


def poll_rss_around(session: WlSession, action, interval: float = 0.05):
    """Run action() while polling; return (result, peak_before, peak_during_after).
    peak_before: OS memory right before action; peak_after: max during+after.
    """
    pid = session.proc.pid
    m0 = proc_mem(pid)
    before = dict(m0) if m0 else {"working_set": 0, "private": 0}
    peak = {"working_set": before["working_set"], "private": before["private"]}
    stop = {"v": False}

    def _poll():
        while not stop["v"]:
            m = proc_mem(pid)
            if m:
                peak["working_set"] = max(peak["working_set"], m["working_set"])
                peak["private"] = max(peak["private"], m["private"])
            time.sleep(interval)

    import threading
    th = threading.Thread(target=_poll, daemon=True)
    th.start()
    try:
        result = action()
    finally:
        time.sleep(0.2)  # let the last write commit
        m1 = proc_mem(pid)
        if m1:
            peak["working_set"] = max(peak["working_set"], m1["working_set"])
            peak["private"] = max(peak["private"], m1["private"])
        stop["v"] = True
        th.join(timeout=2)
    return result, before, peak


def dtype_block_size(caps_entry: dict):
    """(type_size, validated) for a caps entry via the TYPE_SIZES table."""
    dt = caps_entry.get("dtype")
    ts = TYPE_SIZES.get(dt)
    if ts is None:
        return None, False
    nb = caps_entry.get("nbytes", 0)
    return ts, (nb % ts == 0)


def caps_by_name(caps: list) -> dict:
    # weights.caps entries key the tensor name under "tensor" (wl_driver.cpp
    # op_weights_caps); earlier scripts assumed "name".
    return {c.get("tensor") or c.get("name"): c for c in caps}


def first_tensor(caps: list, **match):
    for c in caps:
        if all(c.get(k) == v for k, v in match.items()):
            return c
    return None


def run_drfuzz(model: str, profile: str, driver: str = DRIVER_CPU,
               ops: int = 10000, seed: int = 1, extra: list = None,
               timeout_s: int = 7200, log_path: str = None):
    """Run one drvfuzz leg; return parsed summary + exit code + raw paths."""
    rd = raw_dir("G-A1-1")
    stem = Path(model).stem[:40]
    dump = str(rd / f"drvfuzz_{stem}_{profile}_{seed}.dump.json")
    stderr_log = str(rd / f"drvfuzz_{stem}_{profile}_{seed}.stderr.log")
    transcript = str(rd / f"drvfuzz_{stem}_{profile}_{seed}.transcript.jsonl")
    cmd = [DRVFUZZ, "--driver", driver, "--model", model,
           "--profile", profile, "--ops", str(ops), "--seed", str(seed),
           "--dump", dump, "--stderr-log", stderr_log,
           "--transcript", transcript, "--tmpdir", str(rd)]
    if model == REAL_GGUF:
        cmd += ["--mmap", "--ctx", "2048", "--threads", "8"]
    if extra:
        cmd += list(extra)
    t0 = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
    elapsed = round(time.time() - t0, 1)
    summary = None
    if p.stdout.strip():
        try:
            summary = json.loads(p.stdout[p.stdout.index("{"):])
        except Exception:
            summary = None
    return {
        "cmd": cmd, "exit_code": p.returncode, "elapsed_s": elapsed,
        "summary": summary, "stderr_tail": (p.stderr or "")[-800:],
        "dump": dump, "stderr_log": stderr_log, "transcript": transcript,
    }

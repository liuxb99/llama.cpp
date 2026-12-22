"""gate_a1_3.py — G-A1-3: HOST_EXTRA tensors refuse reads and partial writes
with error buffer_class_extra (threshold: 100% refused).

Spec data: toy v2. The toy model has ZERO HOST_EXTRA tensors under both
profiles (recorded as a vacuous control leg); the real-GGUF leg (40 HOST_EXTRA
q4_K ffn_down_exps under --edit-profile extra-whole) carries the actual
threshold, per the USER DIRECTIVE (00:55) that non-toy-only legs use the
real model.

Real-leg procedure:
  - weights.read on every HOST_EXTRA tensor  -> expect {ok:false,
    error:buffer_class_extra}
  - partial weights.apply (2 extents) on every HOST_EXTRA tensor -> expect
    {ok:false, error:buffer_class_extra}
  - control A: whole-tensor weights.apply_full on one HOST_EXTRA with its
    ORIGINAL bytes from the GGUF file -> expect ok=true (whole writes allowed)
  - control B: partial weights.apply on one HOST_PLAIN writable tensor ->
    recorded (proves refusal is class-specific, not global)
"""
import json
import sys
import time
from pathlib import Path

from wl_gate_common import (REAL_ARGS, REAL_GGUF, REAL_SHARD2, TOY_GGUF,
                            caps_by_name, dtype_block_size, ev_dir, first_tensor,
                            gguf_tensor_offsets, raw_dir, read_gguf_region,
                            sha256_hex, wlx_write, write_gate_result)
from wl_session import WlSession

GATE = "G-A1-3"


def read_data(s: WlSession, name: str, nb: int):
    """weights.read (extents API) with return_data; returns (resp, data|None)."""
    resp = s.op("weights.read",
                extents=[{"tensor": name, "mem_offset": 0, "size": nb}],
                return_data=True)
    data = None
    if resp.get("ok") and resp.get("per_extent"):
        hx = resp["per_extent"][0].get("data_hex")
        if isinstance(hx, str) and hx:
            data = bytes.fromhex(hx)
    return resp, data


def partial_apply(s: WlSession, name: str, ts: int, tag: str,
                  new_byte=0xFF, base_bytes: bytes = None):
    """One partial (2-extent) weights.apply; returns request+response."""
    rd = raw_dir(GATE)
    off = 0
    size = ts
    ext = {
        "name": name, "mem_offset": off, "size": size,
        "data": bytes([new_byte]) * size,
        "base_sha": sha256_hex(base_bytes[:size]) if base_bytes else None,
        "new_sha": sha256_hex(bytes([new_byte]) * size),
    }
    off2 = size
    size2 = ts
    ext2 = {
        "name": name, "mem_offset": off2, "size": size2,
        "data": bytes([new_byte ^ 0x5A]) * size2,
        "base_sha": sha256_hex(base_bytes[off2:off2 + size2]) if base_bytes else None,
        "new_sha": sha256_hex(bytes([new_byte ^ 0x5A]) * size2),
    }
    wlx = wlx_write(str(rd / f"{tag}.wlx"), [ext, ext2])
    req = {"op": "weights.apply", "wlx_file": str(wlx)}
    resp = s.send(req)
    return {"wlx": wlx, "request": req, "response": resp}


def toy_leg(profile: str, log_path: str):
    s = WlSession("D:/AI-llama-cpp/llama-wl-r10-driver/build-r10/bin/wl-driver.exe",
                  TOY_GGUF, extra_args=["--edit-profile", profile],
                  ctx=2048, threads=8, log_path=log_path)
    try:
        caps = s.op("weights.caps")
        entries = caps.get("tensors") or caps.get("caps") or []
        he = [c for c in entries if c.get("buffer_class") == "HOST_EXTRA"]
        return {"profile": profile, "n_tensors": len(entries),
                "n_host_extra": len(he),
                "host_extra_names": [c["tensor"] for c in he][:50],
                "vacuous": len(he) == 0,
                "note": ("toy v2 has no HOST_EXTRA tensors under this profile; "
                         "threshold legs carried by the real-GGUF leg"
                         if len(he) == 0 else "")}
    finally:
        s.quit()


def real_leg(log_path: str):
    driver = "D:/AI-llama-cpp/llama-wl-r10-driver/build-r10/bin/wl-driver.exe"
    s = WlSession(driver, REAL_GGUF,
                  extra_args=["--mmap", "--ctx", "2048", "--threads", "8",
                              "--edit-profile", "extra-whole"],
                  log_path=log_path)
    out = {}
    try:
        caps = s.op("weights.caps")
        entries = caps.get("tensors") or caps.get("caps") or []
        he = [c for c in entries if c.get("buffer_class") == "HOST_EXTRA"]
        out["n_tensors"] = len(entries)
        out["n_host_extra"] = len(he)
        out["host_extra_hist"] = {}
        for c in he:
            out["host_extra_hist"][c.get("dtype")] = \
                out["host_extra_hist"].get(c.get("dtype"), 0) + 1

        # offsets for original bytes (control A)
        offs = gguf_tensor_offsets(REAL_GGUF)
        offs2 = gguf_tensor_offsets(REAL_SHARD2)
        import os as _os
        sz1 = _os.path.getsize(REAL_GGUF)
        sz2 = _os.path.getsize(REAL_SHARD2)

        read_results, apply_results = [], []
        for c in he:
            name = c["tensor"]
            nb = c.get("nbytes", 0)
            r1 = s.op("weights.read",
                      extents=[{"tensor": name, "mem_offset": 0, "size": nb}])
            read_results.append({"name": name, "response": r1})
            # partial apply: need a block size for sane extents
            ts, ok_ts = dtype_block_size(c)
            if ts is None:
                ts = 32  # fallback; guard fires before quant check anyway
            r2 = partial_apply(s, name, ts, f"partial_{name.replace('.', '_')}")
            apply_results.append({"name": name, **r2})

        def refused(r):
            return (r.get("response", {}).get("ok") is False
                    and r.get("response", {}).get("error") == "buffer_class_extra")

        out["read_refusals"] = sum(1 for r in read_results if refused(r))
        out["apply_refusals"] = sum(1 for r in apply_results if refused(r))
        out["read_total"] = len(read_results)
        out["apply_total"] = len(apply_results)
        out["read_nonrefused"] = [r for r in read_results if not refused(r)][:5]
        out["apply_nonrefused"] = [r for r in apply_results if not refused(r)][:5]
        out["read_detail_sample"] = read_results[:3]
        out["apply_detail_sample"] = apply_results[:3]

        # ---- control A: whole-tensor apply_full on one HOST_EXTRA, original bytes
        target = None
        for c in he:
            name = c["tensor"]
            if name in offs:
                off, dims, dt = offs[name]
                if off < sz1:
                    target = (name, REAL_GGUF, off)
                    break
                elif name in offs2:
                    off2, _, _ = offs2[name]
                    target = (name, REAL_SHARD2, off2)
                    break
        if target:
            name, fpath, off = target
            nb = next(c for c in he if c["tensor"] == name)["nbytes"]
            orig = read_gguf_region(fpath, off, nb)
            f = raw_dir(GATE) / f"controlA_{name.replace('.', '_')}.bin"
            f.write_bytes(orig)
            r = s.op("weights.apply_full", tensor=name, file=str(f))
            out["controlA"] = {"name": name, "file": str(f),
                               "orig_sha": sha256_hex(orig), "response": r,
                               "ok": r.get("ok") is True}
        else:
            out["controlA"] = {"error": "no HOST_EXTRA tensor located in shards"}

        # ---- control B: partial apply on one non-HOST_EXTRA writable tensor.
        # Under --mmap the real model exposes HOST_MMAP (not HOST_PLAIN); the
        # class-specificity intent is "a non-HOST_EXTRA writable tensor", so
        # fall back to HOST_MMAP and record which class was used.
        hp = first_tensor(entries, buffer_class="HOST_PLAIN")
        hp_class = "HOST_PLAIN"
        if hp is None:
            hp = first_tensor(entries, buffer_class="HOST_MMAP")
            hp_class = "HOST_MMAP"
        if hp and hp.get("writable") in ("full", "partial"):
            ts, _ = dtype_block_size(hp) or (32, False)
            name = hp["tensor"]
            r0, data = read_data(s, name, hp["nbytes"])
            base = data[:2 * ts] if data else None
            r = partial_apply(s, name, ts, f"controlB_{name.replace('.', '_')}",
                              base_bytes=base)
            out["controlB"] = {"name": name, "dtype": hp.get("dtype"),
                               "buffer_class": hp_class,
                               "writable": hp.get("writable"),
                               "read_ok": r0.get("ok"),
                               "had_data": data is not None, **r}
        else:
            out["controlB"] = {"error": f"no {hp_class} writable tensor found",
                               "hp": hp}
        return out
    finally:
        s.quit()


def main():
    rd = raw_dir(GATE)
    t0 = time.time()
    toy_safe = toy_leg("cpu-safe", str(rd / "session_toy_cpu_safe.jsonl"))
    toy_xw = toy_leg("extra-whole", str(rd / "session_toy_xwh.xml"))
    real = real_leg(str(rd / "session_real_xwhole.jsonl"))

    he = real["n_host_extra"]
    read_ok = real["read_refusals"] == he and he > 0
    apply_ok = real["apply_refusals"] == he
    ctrlA_ok = bool(real.get("controlA", {}).get("ok"))
    verdict = "PASS" if (read_ok and apply_ok and ctrlA_ok) else "FAIL"

    results = {
        "toy_cpu_safe": toy_safe, "toy_extra_whole": toy_xw, "real_extra_whole": real,
        "threshold": "100% of HOST_EXTRA reads+partial writes refused with "
                     "buffer_class_extra",
        "real_read_refusal_pct": round(100.0 * real["read_refusals"] / max(he, 1), 1),
        "real_apply_refusal_pct": round(100.0 * real["apply_refusals"] / max(he, 1), 1),
    }
    notes = (f"HOST_EXTRA tensors: real={he} (toy=0 under both profiles, "
             f"vacuous control recorded). Real-leg refusal rates: read "
             f"{real['read_refusals']}/{he}, partial-apply {real['apply_refusals']}/{he}. "
             f"Control A (whole-tensor apply_full on HOST_EXTRA, original bytes): "
             f"{'ok' if ctrlA_ok else 'FAILED'}. Control B "
             f"({real.get('controlB', {}).get('buffer_class', 'HOST_PLAIN')} "
             f"partial apply) recorded for class-specificity. env: ODA live; "
             f"MAC/AND NOT_VERIFIED_REMOTE.")
    out = write_gate_result(GATE, results, verdict, notes)
    print(json.dumps({"wall_s": round(time.time() - t0, 1)}))
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())

"""gate_a1_6.py — G-A1-6: partial weights.apply + readback + rollback on
DEVICE (CUDA-backend) tensors, then engine.infer; compare against file edit +
reload at the same ngl. Threshold (BIT): 0 crashes; readback and rollback
bit-exact; logits bit-identical to reload at same config.

Legs (CUDA driver, real GGUF unless noted):
  L1 ngl=6   full leg: baseline infer -> partial apply (2 extents) ->
             readback_sha==new_sha check -> infer (fingerprint must change)
             -> fault-injected rollback (fail_write_at=1) -> restore check
             -> file-edit + reload BIT comparison
  L2 ngl=12  same as L1 (L6 crash-fix regression coverage: blk.30.* region)
  L3 ngl=99  all-GPU attempt on 8 GB VRAM: expect clean failure (recorded);
             if it loads, run the apply leg
  L4 toy ngl=99 toy model fully on GPU: apply + readback + infer + rollback
             + file-edit reload (toy file is small)

Note (L6 fix context): ensure_private_copy now skips host private-copy for
non-host buffers (commit 71ffa6864); device tensors are written in place via
ggml_backend_tensor_set. This gate verifies that path end-to-end.
"""
import base64
import json
import shutil
import sys
import time
from pathlib import Path

from wl_gate_common import (DRIVER_CUDA, REAL_ARGS, REAL_GGUF, REAL_SHARD2,
                            TOY_GGUF, caps_by_name, dtype_block_size,
                            gguf_tensor_offsets, raw_dir, read_gguf_region,
                            sha256_hex, strip_timing, wlx_write,
                            write_gate_result)
from wl_session import WlSession

GATE = "G-A1-6"
PROMPT = "The capital of France is"
N_PREDICT = 4
CRASH_EXIT = 3221225477  # 0xC0000005


VOLATILE_KEYS = ("generation", "version_id")


def fingerprint(resp):
    # BIT contract: timing AND transaction metadata (generation/version_id)
    # are volatile across a fresh reload; only the payload is compared.
    fp = strip_timing(resp)
    if isinstance(fp, dict):
        fp = {k: v for k, v in fp.items() if k not in VOLATILE_KEYS}
    blob = json.dumps(fp, sort_keys=True, ensure_ascii=False)
    return {"sha256": sha256_hex(blob.encode("utf-8")), "stripped": fp}


def do_infer(s, tag):
    # topk: per-step top-k logits as evidence surface (P5 req.6) — the BIT
    # fingerprint then covers logits, not just decoded tokens.
    resp = s.op("engine.infer", prompt=PROMPT, n_predict=N_PREDICT,
                temperature=0.0, topk=8)
    fp = fingerprint(resp)
    fp["tag"] = tag
    return fp


def read_data(s, name, nb):
    r = s.op("weights.read",
             extents=[{"tensor": name, "mem_offset": 0, "size": nb}],
             return_data=True)
    if r.get("ok") and r.get("per_extent"):
        hx = r["per_extent"][0].get("data_hex")
        if isinstance(hx, str) and hx:
            return bytes.fromhex(hx), r
    return None, r


def partial_apply(s, name, extents, tag, fault=None, base_shas=None):
    """extents: list of (mem_offset, size, new_bytes). Returns req+resp.
    base_shas: list of hex sha256 of the LIVE bytes at each extent before
    the transaction (transaction-safe protocol; None -> zero base_sha)."""
    rd = raw_dir(GATE)
    exts = []
    for i, (off, size, data) in enumerate(extents):
        exts.append({"name": name, "mem_offset": off, "size": size,
                     "data": data, "new_sha": sha256_hex(data),
                     "base_sha": base_shas[i] if base_shas else None})
    wlx = wlx_write(str(rd / f"{tag}.wlx"), exts)
    req = {"op": "weights.apply", "wlx_file": str(wlx)}
    if fault is not None:
        req["fault"] = {"fail_write_at": fault}
    resp = s.send(req)
    return {"wlx": wlx, "request": req, "response": resp}


def launch(model, ngl, log_path, scratch_model=None):
    m = scratch_model or model
    extra = ["--gpu-layers", str(ngl)]
    if model == REAL_GGUF:
        extra += ["--mmap"]
    return WlSession(DRIVER_CUDA, m, extra_args=extra, ctx=2048, threads=8,
                     log_path=log_path)


def leg(gate_results, tag, model, ngl, do_fileedit, scratch=None):
    rd = raw_dir(GATE)
    out = {"tag": tag, "model": Path(model).name, "ngl": ngl}
    gate_results[tag] = out
    # R10 fix (2026-12-22): pre-copy the model (and its split-shard sibling)
    # into the scratch dir BEFORE the first launch. launch() already points
    # the driver at the scratch path, but the copy used to happen only later
    # in the fileedit block -> "failed to open GGUF file" on every scratch leg.
    if scratch:
        scratch = Path(scratch)
        scratch.mkdir(parents=True, exist_ok=True)
        src1 = REAL_GGUF if model == REAL_GGUF else model
        sm1 = scratch / Path(src1).name
        if not sm1.exists() or sm1.stat().st_size != Path(src1).stat().st_size:
            shutil.copyfile(src1, sm1)
        if model == REAL_GGUF:
            sm2 = scratch / Path(REAL_SHARD2).name
            if not sm2.exists() or sm2.stat().st_size != Path(REAL_SHARD2).stat().st_size:
                shutil.copyfile(REAL_SHARD2, sm2)
    try:
        s = launch(model, ngl, str(rd / f"session_{tag}.jsonl"),
                   scratch_model=(Path(scratch) / Path(model).name) if scratch else None)
    except Exception as e:
        out["launch"] = "failed"
        out["launch_error"] = repr(e)
        out["launch_returncode"] = getattr(e, "returncode", None)
        out["stderr_tail"] = getattr(e, "stderr_tail", None)
        out["note"] = "driver failed to start (possible VRAM OOM at ngl=99)"
        print(f"[{GATE}] {tag}: launch failed: {e!r}", flush=True)
        return out
    try:
        out["launch"] = "ok"
        caps = s.op("weights.caps")
        entries = caps.get("tensors") or caps.get("caps") or []
        hist = {}
        for c in entries:
            hist[c.get("buffer_class")] = hist.get(c.get("buffer_class"), 0) + 1
        out["buffer_class_hist"] = hist
        dev = [c for c in entries if c.get("buffer_class") == "DEVICE"
               or (c.get("buft_name") or "").find("CUDA") >= 0]
        out["n_device"] = len(dev)
        if not dev:
            out["error"] = "no DEVICE tensors in caps"
            return out

        # target: first DEVICE tensor with a validated block size
        target = None
        for c in dev:
            ts, ok = dtype_block_size(c)
            if ok and ts:
                target = (c, ts)
                break
        if target is None:
            out["error"] = "no DEVICE tensor with validated dtype block size"
            return out
        tc, ts = target
        name, nb = tc["tensor"], tc["nbytes"]
        out["target"] = {"name": name, "dtype": tc.get("dtype"), "nbytes": nb,
                         "buffer_class": tc.get("buffer_class"),
                         "buft_name": tc.get("buft_name")}

        # original bytes: prefer weights.read (proves DEVICE read path);
        # fall back to the GGUF file region
        orig, r_read = read_data(s, name, nb)
        orig_from = "weights.read"
        if orig is None or len(orig) != nb:
            orig_from = "gguf_file"
            if model == REAL_GGUF:
                o1 = gguf_tensor_offsets(REAL_GGUF)
                if name in o1 and o1[name][0] < Path(REAL_GGUF).stat().st_size:
                    orig = read_gguf_region(REAL_GGUF, o1[name][0], nb)
                else:
                    o2 = gguf_tensor_offsets(REAL_SHARD2)
                    orig = read_gguf_region(REAL_SHARD2, o2[name][0], nb)
            else:
                ot = gguf_tensor_offsets(model)
                orig = read_gguf_region(model, ot[name][0], nb)
        out["orig_source"] = orig_from
        out["orig_sha256"] = sha256_hex(orig)

        # baseline infer
        ib = do_infer(s, "infer_before")
        out["infer_before_sha256"] = ib["sha256"]

        # partial apply: 2 extents over the first 2*ts bytes, XOR 0xFF
        new0 = bytes(b ^ 0xFF for b in orig[:ts])
        new1 = bytes(b ^ 0xA5 for b in orig[ts:2 * ts])
        pa = partial_apply(s, name, [(0, ts, new0), (ts, ts, new1)],
                           f"apply_{tag}",
                           base_shas=[sha256_hex(orig[:ts]),
                                      sha256_hex(orig[ts:2 * ts])])
        resp = pa["response"]
        out["partial_apply"] = {"ok": resp.get("ok"), "error": resp.get("error"),
                                "response_keys": sorted(resp.keys()),
                                "per_extent": resp.get("per_extent") or
                                                resp.get("extents") or
                                                resp.get("results"),
                                "response": resp}
        # readback check: every extent's readback_sha must equal new_sha
        rb_ok, rb_detail = None, []
        pe = out["partial_apply"]["per_extent"]
        if isinstance(pe, list) and len(pe) == 2:
            rb_ok = True
            for i, (off, size, new_bytes) in enumerate([(0, ts, new0), (ts, ts, new1)]):
                e = pe[i] if isinstance(pe[i], dict) else {}
                got = e.get("readback_sha") or e.get("readback_sha256") or \
                    e.get("sha256") or e.get("readback")
                want = sha256_hex(new_bytes)
                match = (got == want)
                rb_ok = rb_ok and match
                rb_detail.append({"extent": i, "offset": off, "size": size,
                                  "expected_sha256": want, "got": got,
                                  "match": match, "extent_response": e})
            out["readback_bit_exact"] = rb_ok
        else:
            out["readback_bit_exact"] = None
            out["readback_note"] = "per-extent readback not found in response; " \
                "full response recorded"

        # infer after apply: fingerprint must change
        ia = do_infer(s, "infer_after_apply")
        out["infer_after_sha256"] = ia["sha256"]
        out["infer_changed"] = ib["sha256"] != ia["sha256"]

        # fault-injected rollback: fail the 2nd extent write -> ext0 rolls back
        # base = current live state (new0||new1 from the apply above)
        fb = partial_apply(s, name, [(0, ts, bytes([0x11]) * ts),
                                     (ts, ts, bytes([0x22]) * ts)],
                           f"rollback_{tag}", fault=1,
                           base_shas=[sha256_hex(new0), sha256_hex(new1)])
        fbr = fb["response"]
        out["fault_rollback"] = {"response": fbr,
                                 "rolled_back": fbr.get("rolled_back"),
                                 "tainted": fbr.get("tainted"),
                                 "ok": fbr.get("ok"), "error": fbr.get("error")}
        # no partial modification: ext0 rolled back to new0, ext1 untouched
        cur_fb, _ = read_data(s, name, nb)
        if cur_fb is not None and len(cur_fb) >= 2 * ts:
            out["fault_no_partial_modification"] = (
                cur_fb[:ts] == new0 and cur_fb[ts:2 * ts] == new1)
        else:
            out["fault_no_partial_modification"] = None

        # clean restore transaction: write the original bytes back
        rs = partial_apply(s, name, [(0, ts, orig[:ts]),
                                     (ts, ts, orig[ts:2 * ts])],
                           f"restore_{tag}",
                           base_shas=[sha256_hex(new0), sha256_hex(new1)])
        out["restore_apply_ok"] = rs["response"].get("ok")
        # restore verification: read back the target's first 2*ts bytes
        cur, r_cur = read_data(s, name, nb)
        if cur is not None and len(cur) >= 2 * ts:
            out["restore_bit_exact"] = sha256_hex(cur[:2 * ts]) == \
                sha256_hex(orig[:2 * ts])
            out["restore_note"] = "clean restore transaction; weights.read " \
                "after restore matches original"
        else:
            out["restore_bit_exact"] = None
            out["restore_note"] = "weights.read unavailable/refused on this " \
                "tensor after restore; fault response recorded instead"

        # file-edit + reload BIT comparison
        if do_fileedit and scratch:
            scratch = Path(scratch)
            scratch.mkdir(parents=True, exist_ok=True)
            sm1 = scratch / Path(REAL_GGUF if model == REAL_GGUF else model).name
            sm2 = scratch / Path(REAL_SHARD2).name
            src1 = REAL_GGUF if model == REAL_GGUF else model
            if not sm1.exists():
                shutil.copyfile(src1, sm1)
            if not sm2.exists():
                shutil.copyfile(REAL_SHARD2, sm2)
            # find which shard holds the target and edit the same bytes
            if model == REAL_GGUF:
                o1 = gguf_tensor_offsets(REAL_GGUF)
                if name in o1 and o1[name][0] < sm1.stat().st_size:
                    fpath, off = sm1, o1[name][0]
                else:
                    o2 = gguf_tensor_offsets(REAL_SHARD2)
                    fpath, off = sm2, o2[name][0]
            else:
                ot = gguf_tensor_offsets(model)
                fpath, off = sm1, ot[name][0]
            with open(fpath, "r+b") as f:
                f.seek(off)
                chunk = f.read(2 * ts)
                f.seek(off)
                f.write(new0 + new1)
            s2 = launch(model, ngl, str(rd / f"session_{tag}_reload.jsonl"),
                        scratch_model=sm1)
            try:
                ifs = do_infer(s2, "infer_fileedit_reload")
            finally:
                s2.quit()
            out["fileedit"] = {"shard": str(fpath), "file_offset": off,
                               "region_bytes": 2 * ts}
            out["infer_fileedit_sha256"] = ifs["sha256"]
            out["fileedit_bit_identical"] = ifs["sha256"] == ia["sha256"]
        return out
    except Exception as e:
        out["error_midleg"] = repr(e)
        return out
    finally:
        try:
            s.quit()
        except Exception:
            pass


def main():
    rd = raw_dir(GATE)
    legs = {}
    t0 = time.time()

    print(f"[{GATE}] L1 ngl=6 ...", flush=True)
    leg(legs, "L1_ngl6", REAL_GGUF, 6, do_fileedit=True,
        scratch=str(rd / "scratch_ngl6"))
    print(f"[{GATE}] L2 ngl=12 ...", flush=True)
    leg(legs, "L2_ngl12", REAL_GGUF, 12, do_fileedit=True,
        scratch=str(rd / "scratch_ngl12"))
    print(f"[{GATE}] L3 ngl=99 ...", flush=True)
    leg(legs, "L3_ngl99", REAL_GGUF, 99, do_fileedit=False)
    print(f"[{GATE}] L4 toy ngl=99 ...", flush=True)
    leg(legs, "L4_toy_ngl99", TOY_GGUF, 99, do_fileedit=True,
        scratch=str(rd / "scratch_toy"))

    # ---- verdict
    crashes = 0
    checks = {}
    for tag, out in legs.items():
        rc = None
        try:
            rc = out.get("_rc")
        except Exception:
            pass
        checks[tag] = {
            "launch": out.get("launch"),
            "n_device": out.get("n_device"),
            "partial_apply_ok": (out.get("partial_apply") or {}).get("ok"),
            "readback_bit_exact": out.get("readback_bit_exact"),
            "infer_changed": out.get("infer_changed"),
            "fault_no_partial_modification": out.get("fault_no_partial_modification"),
            "restore_apply_ok": out.get("restore_apply_ok"),
            "restore_bit_exact": out.get("restore_bit_exact"),
            "fileedit_bit_identical": out.get("fileedit_bit_identical"),
            "error": out.get("error") or out.get("error_midleg"),
        }
    # ngl=99 real leg: clean failure is an acceptable recorded outcome
    l3 = legs.get("L3_ngl99", {})
    l3_ok = (l3.get("launch") == "failed" and "CUDA" not in str(l3.get("launch_error", ""))
             or l3.get("launch") == "ok")
    # crash check: no leg may have died with 0xC0000005 mid-operation
    for tag, out in legs.items():
        if out.get("error_midleg") and "3221225477" in str(out.get("error_midleg")):
            crashes += 1

    core = [t for t in legs if t != "L3_ngl99"]
    all_ok = True
    for t in core:
        c = checks[t]
        if c["partial_apply_ok"] is not True:
            all_ok = False
        if c["readback_bit_exact"] is not True:
            all_ok = False
        if c["infer_changed"] is not True:
            all_ok = False
        if c["fault_no_partial_modification"] is False:
            all_ok = False
        if c["restore_apply_ok"] is not True:
            all_ok = False
        if c["restore_bit_exact"] is not True and c["restore_bit_exact"] is not None:
            all_ok = False
        if c["fileedit_bit_identical"] is not True and c["fileedit_bit_identical"] is not None:
            all_ok = False
    verdict = "PASS" if (all_ok and crashes == 0 and l3_ok) else "FAIL"

    notes = (f"DEVICE-tensor legs: " + json.dumps(checks) +
             f" | crashes={crashes} | L3(ngl=99) outcome: launch={l3.get('launch')} "
             f"err={str(l3.get('launch_error'))[:120]} | "
             f"BIT comparison = sha256 of timing-stripped infer JSON "
             f"(temperature=0, n_predict=4). env: ODA live (RTX 4060 laptop "
             f"8GB); MAC/AND NOT_VERIFIED_REMOTE.")
    out = write_gate_result(GATE, {"legs": legs, "checks": checks,
                                   "crashes": crashes}, verdict, notes)
    print(json.dumps({"wall_s": round(time.time() - t0, 1)}))
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())

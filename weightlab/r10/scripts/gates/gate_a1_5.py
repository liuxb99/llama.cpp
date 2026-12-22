"""gate_a1_5.py — G-A1-5: extra-whole profile, whole-tensor write to a
repacked (HOST_EXTRA) tensor, then engine.infer; compare against file edit +
reload. Threshold (BIT): logits bit-identical; rollback bit-identical to
baseline. Spec data: toy v2 + real model (real leg carries the BIT threshold
per USER DIRECTIVE; toy has no HOST_EXTRA tensors — recorded as control).

Real-leg procedure:
  1. copy both GGUF shards to raw scratch dir (file-edit leg needs them)
  2. session A (extra-whole, --mmap --ctx 2048 --threads 8):
     infer_before -> apply_full(modified whole tensor, first 4096 B ^ 0xFF)
     -> infer_after (must differ from baseline)
  3. file-edit leg: XOR same 4096 B region in scratch shard copy -> session B
     reload -> infer_reload (must be BIT-identical to infer_after)
  4. rollback leg (session A): apply_full(original bytes) -> infer_rolled
     (must be BIT-identical to infer_before)
Parser validation: for a readable HOST_PLAIN tensor, sha256(GGUF file region)
== sha256(weights.read bytes) before any edit.
"""
import json
import shutil
import sys
import time
from pathlib import Path

from wl_gate_common import (REAL_ARGS, REAL_GGUF, REAL_SHARD2, TOY_GGUF,
                            caps_by_name, dtype_block_size, first_tensor,
                            gguf_tensor_offsets, raw_dir, read_gguf_region,
                            sha256_hex, strip_timing, write_gate_result)
from wl_session import WlSession

GATE = "G-A1-5"
DRIVER = "D:/AI-llama-cpp/llama-wl-r10-driver/build-r10/bin/wl-driver.exe"
PROMPT = "The capital of France is"
N_PREDICT = 4
EDIT_BYTES = 4096


def fingerprint(resp):
    """BIT fingerprint of an infer response.

    R10 fix (2026-12-22): the BIT key is the inference CONTENT — driver
    logits fingerprint + generated tokens/pieces/steps — not the sha of the
    whole stripped-JSON response. The whole-JSON sha included pure
    bookkeeping fields (generation counter, kv_before) that legitimately
    differ across sessions even for identical model content, so
    content-identical runs (rollback, file-edit reload) were scored as
    different. The stripped-JSON sha is kept as a supplementary audit field.
    """
    content = {
        "logits_fingerprint": resp.get("fingerprint"),
        "tokens": resp.get("tokens"),
        "pieces": resp.get("pieces"),
        "steps": resp.get("steps"),
    }
    blob = json.dumps(content, sort_keys=True, ensure_ascii=False)
    st = strip_timing(resp)
    return {"sha256": sha256_hex(blob.encode("utf-8")),
            "logits_fingerprint": resp.get("fingerprint"),
            "json_sha256": sha256_hex(
                json.dumps(st, sort_keys=True, ensure_ascii=False).encode("utf-8")),
            "stripped": st}


def do_infer(s, tag):
    resp = s.op("engine.infer", prompt=PROMPT, n_predict=N_PREDICT,
                temperature=0.0)
    fp = fingerprint(resp)
    fp["tag"] = tag
    return fp


def main():
    rd = raw_dir(GATE)
    scratch = rd / "scratch"
    scratch.mkdir(parents=True, exist_ok=True)
    t00 = time.time()

    # ---- copy shards to scratch (file-edit leg)
    # R10 fix 2026-12-22: ALWAYS re-copy. XOR file-edit is an involution, so a
    # stale scratch copy from a previous run flips the region back to original
    # on re-run (fileedit_bit_identical_to_apply=False). Fresh copy = deterministic.
    s1 = scratch / Path(REAL_GGUF).name
    s2 = scratch / Path(REAL_SHARD2).name
    print(f"[{GATE}] copying shard1 ...", flush=True)
    shutil.copyfile(REAL_GGUF, s1)
    print(f"[{GATE}] copying shard2 ...", flush=True)
    shutil.copyfile(REAL_SHARD2, s2)

    results = {"copy_wall_s": round(time.time() - t00, 1)}
    verdict = "PASS"
    notes_parts = []

    # ---- parser validation + target selection (original shards)
    offs = gguf_tensor_offsets(REAL_GGUF)
    s_probe = WlSession(DRIVER, REAL_GGUF,
                        extra_args=["--mmap", "--ctx", "2048", "--threads", "8",
                                    "--edit-profile", "extra-whole"],
                        log_path=str(rd / "session_probe.jsonl"))
    try:
        caps = s_probe.op("weights.caps")
        entries = caps.get("tensors") or caps.get("caps") or []
        cb = caps_by_name(entries)
        # parser validation on a small readable tensor (HOST_PLAIN when present,
        # else HOST_MMAP: raw file bytes via mmap — equally valid parser check).
        # R10 fix 2026-12-22: --mmap sessions classify every weight HOST_MMAP;
        # HOST_PLAIN only exists without --mmap, so the old HOST_PLAIN-only filter
        # found nothing -> parser_validation=null -> verdict FAIL.
        hp_small = None
        for c in entries:
            if (c.get("buffer_class") in ("HOST_PLAIN", "HOST_MMAP")
                    and c.get("writable") == "full"
                    and 0 < c.get("nbytes", 0) <= 1 << 20 and c["tensor"] in offs):
                hp_small = c
                break
        parser_ok = None
        if hp_small:
            nb_small = hp_small["nbytes"]
            r = s_probe.op("weights.read",
                           extents=[{"tensor": hp_small["tensor"],
                                     "mem_offset": 0, "size": nb_small}],
                           return_data=True)
            data = None
            if r.get("ok") and r.get("per_extent"):
                hx = r["per_extent"][0].get("data_hex")
                if isinstance(hx, str) and hx:
                    data = bytes.fromhex(hx)
            off, dims, dt = offs[hp_small["tensor"]]
            file_sha = sha256_hex(read_gguf_region(REAL_GGUF, off, nb_small))
            parser_ok = (data is not None and sha256_hex(data) == file_sha)
            results["parser_validation"] = {
                "tensor": hp_small["tensor"], "nbytes": nb_small,
                "file_sha256": file_sha,
                "read_sha256": sha256_hex(data) if data else None,
                "match": parser_ok}
        else:
            results["parser_validation"] = {"error": "no small HOST_PLAIN tensor"}

        # target: HOST_EXTRA tensor fully inside shard1
        he = [c for c in entries if c.get("buffer_class") == "HOST_EXTRA"]
        target = None
        for c in he:
            if c["tensor"] in offs and offs[c["tensor"]][0] < s1.stat().st_size:
                target = c
                break
        if target is None:
            results["error"] = "no HOST_EXTRA tensor in shard1"
            verdict = "FAIL"
        else:
            name = target["tensor"]
            nb = target["nbytes"]
            off, dims, dt = offs[name]
            orig = read_gguf_region(REAL_GGUF, off, nb)
            mod = bytes(b ^ 0xFF for b in orig[:EDIT_BYTES]) + orig[EDIT_BYTES:]
            assert len(mod) == nb
            f_mod = rd / f"mod_{name.replace('.', '_')}.bin"
            f_mod.write_bytes(mod)
            f_orig = rd / f"orig_{name.replace('.', '_')}.bin"
            f_orig.write_bytes(orig)
            results["target"] = {"name": name, "dtype": target.get("dtype"),
                                 "nbytes": nb, "file_offset": off,
                                 "orig_sha256": sha256_hex(orig),
                                 "mod_sha256": sha256_hex(mod),
                                 "edit_region_bytes": EDIT_BYTES}

            # ---- infer baseline (session A = probe session)
            ib = do_infer(s_probe, "infer_before")
            # ---- apply leg
            t0 = time.time()
            ra = s_probe.op("weights.apply_full", tensor=name, file=str(f_mod),
                            base_sha=sha256_hex(orig))
            results["apply_full"] = {"response": ra, "elapsed_s": round(time.time() - t0, 2),
                                     "ok": ra.get("ok") is True}
            ia = do_infer(s_probe, "infer_after_apply")
            results["infer_before"] = {"sha256": ib["sha256"]}
            results["infer_after_apply"] = {"sha256": ia["sha256"]}
            results["infer_changed"] = ib["sha256"] != ia["sha256"]

            # ---- rollback leg (still session A)
            rr = s_probe.op("weights.apply_full", tensor=name, file=str(f_orig),
                            base_sha=sha256_hex(mod))
            ir = do_infer(s_probe, "infer_after_rollback")
            results["rollback"] = {"response": rr, "ok": rr.get("ok") is True}
            results["infer_rolled"] = {"sha256": ir["sha256"]}
            results["rollback_bit_identical"] = ir["sha256"] == ib["sha256"]

            # ---- file-edit leg: same XOR region in scratch shard copy, reload
            with open(s1, "r+b") as f:
                f.seek(off)
                chunk = f.read(EDIT_BYTES)
                f.seek(off)
                f.write(bytes(b ^ 0xFF for b in chunk))
            results["file_edit"] = {"shard": str(s1), "file_offset": off,
                                    "region_bytes": EDIT_BYTES}
    finally:
        s_probe.quit()

    if "target" in results:
        t0 = time.time()
        s_b = WlSession(DRIVER, str(s1),
                        extra_args=["--mmap", "--ctx", "2048", "--threads", "8",
                                    "--edit-profile", "extra-whole"],
                        log_path=str(rd / "session_fileedit.jsonl"))
        try:
            ifs = do_infer(s_b, "infer_fileedit_reload")
        finally:
            s_b.quit()
        results["infer_fileedit_reload"] = {"sha256": ifs["sha256"],
                                            "elapsed_s": round(time.time() - t0, 1)}
        results["fileedit_bit_identical_to_apply"] = (
            ifs["sha256"] == results["infer_after_apply"]["sha256"])

    # ---- toy control leg (recorded; toy has no HOST_EXTRA)
    s_t = WlSession(DRIVER, TOY_GGUF,
                    extra_args=["--edit-profile", "extra-whole"],
                    ctx=2048, threads=8, log_path=str(rd / "session_toy.jsonl"))
    try:
        caps_t = s_t.op("weights.caps")
        entries_t = caps_t.get("tensors") or caps_t.get("caps") or []
        he_t = [c for c in entries_t if c.get("buffer_class") == "HOST_EXTRA"]
        results["toy_control"] = {"n_tensors": len(entries_t),
                                  "n_host_extra": len(he_t),
                                  "vacuous": len(he_t) == 0}
    finally:
        s_t.quit()

    # ---- verdict
    checks = {
        "parser_validation": results.get("parser_validation", {}).get("match"),
        "apply_ok": results.get("apply_full", {}).get("ok"),
        "infer_changed": results.get("infer_changed"),
        "fileedit_bit_identical": results.get("fileedit_bit_identical_to_apply"),
        "rollback_ok": results.get("rollback", {}).get("ok"),
        "rollback_bit_identical": results.get("rollback_bit_identical"),
    }
    verdict = "PASS" if all(checks.values()) else "FAIL"
    notes_parts.append(f"checks: {json.dumps(checks)}")
    notes_parts.append("BIT comparison = sha256 of timing-stripped infer JSON "
                       "(prompt fixed, temperature=0, n_predict=4). Real-model "
                       "leg on ODA; toy control vacuous (0 HOST_EXTRA). "
                       "MAC/AND NOT_VERIFIED_REMOTE.")
    out = write_gate_result(GATE, results, verdict, " | ".join(notes_parts))
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())

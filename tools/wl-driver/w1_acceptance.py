#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
R11 W1 acceptance harness (spec 04_R11_SPEC.md S0-W1 / 06_R11_ACCEPTANCE.md, D-03 P0-2).

Runs the R11 wl-driver against the real Qwen4-35B-A3B GGUF and verifies:
  T-1  raw + stop_at_eog=false  == R10 baseline (fingerprint / n_generated / text)
  T-2  auto mode: IT2, ID3, IT5 terminate at EOG (stop_reason == "eog")
  T-3  stop_strings match across token boundaries
  T-4  stop-reason precedence: eog > stop_string (same step); chronological
       first-fire wins; budget only when nothing fires
  T-5  enable_thinking true/false renders without template errors
  T-6  reproducibility: identical request -> identical fingerprint

Usage:  python w1_acceptance.py [--only T1,T2] [--out DIR]
"""
import argparse, json, os, re, subprocess, sys, threading, time

DRIVER = r"D:\AI-llama-cpp\llama-wl-r11-driver\build-r11\bin\wl-driver.exe"
MODEL  = r"D:\GGUF\Qwen4-35B-A3B-UD-IQ4_XS\Qwen4-35B-A3B-abliterated-UD-IQ4_XS-00001-of-00002.gguf"
Q40    = r"D:\AI-llama-cpp\llama-wl-r10-effect\weightlab\r10\experiments\real-model-effect\questions_40.json"
BASE   = r"D:\AI-llama-cpp\llama-wl-r10-effect\weightlab\r10\experiments\real-model-effect\results\baseline40.json"
SEED, TEMPERATURE, CTX, THREADS = 1337, 0.0, 4096, 8

# ---------------------------------------------------------------- session ----
class DriverSession:
    def __init__(self, driver=None):
        self.cmd = [driver or DRIVER, "--model", MODEL, "--edit-profile", "cpu-safe",
                    "--mmap", "--ctx", str(CTX), "--threads", str(THREADS)]
        self.t0 = time.time()
        self.proc = subprocess.Popen(self.cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.PIPE, text=True, encoding="utf-8",
                                     errors="replace", bufsize=1)
        self.stderr_lines = []
        threading.Thread(target=self._drain, daemon=True).start()
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError("driver died before ready: " + "\n".join(self.stderr_lines[-20:]))
        self.ready = json.loads(line)
        self.load_s = time.time() - self.t0

    def _drain(self):
        for line in self.proc.stderr:
            self.stderr_lines.append(line.rstrip("\n"))

    def send(self, op):
        self.proc.stdin.write(json.dumps(op) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError("driver died; stderr tail:\n" + "\n".join(self.stderr_lines[-30:]))
        return json.loads(line)

    def infer(self, request_id, prompt, n_predict, **kw):
        op = {"op": "engine.infer", "prompt": prompt, "n_predict": n_predict,
              "seed": SEED, "temperature": TEMPERATURE, "reset": True,
              "request_id": request_id}
        op.update(kw)
        return self.send(op)

    def close(self):
        try: self.proc.stdin.close()
        except Exception: pass
        try: self.proc.wait(timeout=30)
        except Exception: self.proc.kill()

def text_of(resp):
    return "".join(resp.get("pieces", []))

# ------------------------------------------------------------------ tests ----
R10REF = os.path.join(os.path.dirname(os.path.abspath(__file__)), "r10_reference_40.json")


def run_t1(d, questions, baseline, results, r10ref_path=None):
    """T-1: raw + stop_at_eog=false must be bit-identical to the final-R10 driver.

    Primary comparison target: r10_reference_40.json — the FINAL verified R10
    driver (build-r10-r2, G-R-2 identity, build_hash 2f638278..., source ==
    97431bd8a) over the same 40 questions, recorded under the CURRENT
    fingerprint definition.

    baseline40.json (frozen 28/40) is a SECONDARY check: its fingerprints predate
    commit f46423db6 (MTP block decode folded into the inference fingerprint,
    2026-12-22 20:18), so its fingerprint field is unreachable by any existing
    binary even with bit-identical logits. Its text/n_generated remain valid.
    """
    ref_path = r10ref_path or R10REF
    if not os.path.exists(ref_path):
        results["T1"] = {"verdict": "NOT_VERIFIED",
                         "note": f"R10 reference missing: {ref_path}. Run r10_reference_40.py first."}
        print(f"[T1] NOT_VERIFIED: missing {ref_path}", flush=True)
        return
    rmap = {r["id"]: r for r in json.load(open(ref_path, encoding="utf-8"))["results"]}
    bmap = {r["id"]: r for r in baseline["results"]}
    recs = []
    n_fp = n_gen = n_txt = n_btxt = n_bgen = 0
    for q in questions:
        t0 = time.time()
        r = d.infer("t1-" + q["id"], q["prompt"], q["n_predict"],
                    chat_template="raw", stop_at_eog=False)
        dt = time.time() - t0
        b = bmap.get(q["id"])
        rf = rmap.get(q["id"])
        if not r.get("ok") or rf is None:
            recs.append({"id": q["id"], "ok": bool(r.get("ok")), "error": r.get("error"), "s": dt})
            continue
        fp_ok = r["fingerprint"] == rf["fingerprint"]
        gen_ok = r["n_generated"] == rf["n_generated"]
        txt_ok = text_of(r) == rf["text"]
        btxt_ok = b is not None and text_of(r) == b.get("response")
        bgen_ok = b is not None and r["n_generated"] == b["n_generated"]
        n_fp += fp_ok; n_gen += gen_ok; n_txt += txt_ok
        n_btxt += btxt_ok; n_bgen += bgen_ok
        recs.append({"id": q["id"], "ok": True, "fingerprint_match": fp_ok,
                     "n_generated_match": gen_ok, "text_match": txt_ok,
                     "frozen_baseline_text_match": btxt_ok, "frozen_baseline_gen_match": bgen_ok,
                     "fp": r["fingerprint"][:16], "fp_r10ref": rf["fingerprint"][:16],
                     "fp_base": (b or {}).get("fingerprint", "?")[:16],
                     "n_generated": r["n_generated"], "n_generated_r10ref": rf["n_generated"],
                     "stop_reason": r.get("stop_reason"), "chat_template_mode": r.get("chat_template_mode"),
                     "s": round(dt, 1)})
        print(f"[T1] {q['id']:4s} fp={'OK' if fp_ok else 'FAIL'} gen={'OK' if gen_ok else 'FAIL'}"
              f" txt={'OK' if txt_ok else 'FAIL'}"
              f" base_txt={'OK' if btxt_ok else 'FAIL'} base_gen={'OK' if bgen_ok else 'FAIL'} ({dt:.0f}s)", flush=True)
    total = len(questions)
    verdict = (n_fp == total and n_gen == total and n_txt == total)
    results["T1"] = {"verdict": "PASS" if verdict else "FAIL",
                     "fingerprint_matches": f"{n_fp}/{total}",
                     "n_generated_matches": f"{n_gen}/{total}",
                     "text_matches": f"{n_txt}/{total}",
                     "frozen_baseline_text_matches": f"{n_btxt}/{total}",
                     "frozen_baseline_gen_matches": f"{n_bgen}/{total}",
                     "r10ref": ref_path,
                     "note": ("Primary: final-R10 driver reference (current fingerprint definition). "
                              "Frozen baseline40.json fingerprints predate MTP-fold commit f46423db6 "
                              "and are recorded as fp_base for provenance only."),
                     "records": recs}
    print(f"[T1] VERDICT: {results['T1']['verdict']} "
          f"fp={n_fp}/{total} gen={n_gen}/{total} txt={n_txt}/{total} "
          f"base_txt={n_btxt}/{total} base_gen={n_bgen}/{total}", flush=True)

def run_t2(d, questions, results):
    """T-2: auto mode terminates IT2/ID3/IT5 at EOG."""
    targets = [q for q in questions if q["id"] in ("IT2", "ID3", "IT5")]
    recs = []
    for q in targets:
        t0 = time.time()
        r = d.infer("t2-" + q["id"], q["prompt"], q["n_predict"], chat_template="auto")
        dt = time.time() - t0
        txt = text_of(r)
        rec = {"id": q["id"], "ok": r.get("ok"), "stop_reason": r.get("stop_reason"),
               "n_generated": r.get("n_generated"), "text": txt,
               "template_sha": r.get("template_sha"), "prompt_tokens_sha": r.get("prompt_tokens_sha"),
               "enable_thinking": r.get("enable_thinking"), "s": round(dt, 1)}
        recs.append(rec)
        print(f"[T2] {q['id']:4s} stop_reason={rec['stop_reason']} gen={rec['n_generated']} ({dt:.0f}s)\n"
              f"     text tail: ...{txt[-80:]!r}", flush=True)
    eog_ok = all(x.get("stop_reason") == "eog" for x in recs) and len(recs) == 3
    results["T2"] = {"verdict": "PASS" if eog_ok else "FAIL", "records": recs}
    print(f"[T2] VERDICT: {results['T2']['verdict']}", flush=True)
    # discover the EOG string for T-4 (the last piece of an eog-terminated gen)
    eog_str = ""
    for x in recs:
        if x.get("stop_reason") == "eog" and x.get("text"):
            for tok in (" <|im_end|>", "<|im_end|>", " <|endoftext|>", "<|endoftext|>"):
                if x["text"].endswith(tok):
                    eog_str = tok
                    break
            if not eog_str:
                # fall back: longest trailing special-looking run
                m = re.search(r"(<\|[^|]*\|>\s*)$", x["text"])
                if m: eog_str = m.group(1).rstrip()
            break
    return eog_str

def run_t3(d, results):
    """T-3: stop strings match across token boundaries."""
    prompt = ("Repeat this sentence exactly, word for word, and nothing else:\n"
              "THE QUICK BROWN FOX JUMPS OVER THE LAZY DOG")
    r = d.infer("t3-stopstring", prompt, 96, chat_template="auto",
                stop_strings=["BROWN FOX"])
    txt = text_of(r)
    pieces = r.get("pieces", [])
    # did the stop string span >=2 pieces?
    spanned = False
    if r.get("stopped_at") == "BROWN FOX":
        joined = "".join(pieces)
        spanned = joined.endswith("BROWN FOX")
        # count pieces contributing to the tail stop string
        tail, npcs = "", 0
        for p in reversed(pieces):
            tail = p + tail
            npcs += 1
            if tail.startswith("BROWN FOX") or "BROWN FOX" in tail:
                break
        spanned = npcs >= 2
    ok = (r.get("ok") and r.get("stop_reason") == "stop_string"
          and r.get("stopped_at") == "BROWN FOX" and spanned)
    results["T3"] = {"verdict": "PASS" if ok else "FAIL",
                     "stop_reason": r.get("stop_reason"), "stopped_at": r.get("stopped_at"),
                     "stop_string_spanned_multiple_pieces": spanned,
                     "n_generated": r.get("n_generated"), "text_tail": txt[-100:],
                     "error": r.get("error")}
    print(f"[T3] VERDICT: {results['T3']['verdict']} stop_reason={r.get('stop_reason')} "
          f"stopped_at={r.get('stopped_at')!r} spanned={spanned}", flush=True)

def run_t4(d, results, eog_str):
    """T-4: precedence rules eog > stop_string (same step); chronological; budget."""
    out = {}
    # (a) same-step: stop string == EOG text -> eog must win
    if eog_str:
        r = d.infer("t4-samestep", "Say hello and nothing else.", 32,
                    chat_template="auto", stop_strings=[eog_str])
        out["same_step_eog_vs_stopstring"] = {
            "stop_strings": [eog_str], "stop_reason": r.get("stop_reason"),
            "stopped_at": r.get("stopped_at"), "n_generated": r.get("n_generated")}
        out["same_step_ok"] = r.get("stop_reason") == "eog"
        print(f"[T4a] same-step stop_strings={eog_str!r} -> stop_reason={r.get('stop_reason')}", flush=True)
    # (b) chronological: mid-generation stop string fires before EOG
    r = d.infer("t4-chrono", "Say hello and nothing else.", 32,
                chat_template="auto", stop_strings=["hello"])
    out["chronological_stopstring_before_eog"] = {
        "stop_reason": r.get("stop_reason"), "stopped_at": r.get("stopped_at"),
        "n_generated": r.get("n_generated")}
    out["chrono_ok"] = r.get("stop_reason") == "stop_string" and r.get("stopped_at") == "hello"
    print(f"[T4b] mid-gen stop -> stop_reason={r.get('stop_reason')} stopped_at={r.get('stopped_at')!r}", flush=True)
    # (c) budget: nothing fires, n_predict exhausted
    r = d.infer("t4-budget", "Count from 1 to 50, one per line.", 4,
                chat_template="raw", stop_at_eog=False)
    out["budget_exhausted"] = {"stop_reason": r.get("stop_reason"),
                               "n_generated": r.get("n_generated")}
    out["budget_ok"] = r.get("stop_reason") == "budget" and r.get("n_generated") == 4
    print(f"[T4c] budget -> stop_reason={r.get('stop_reason')} n={r.get('n_generated')}", flush=True)
    verdict = out.get("same_step_ok", False) and out["chrono_ok"] and out["budget_ok"]
    results["T4"] = {"verdict": "PASS" if verdict else "FAIL", "detail": out}
    print(f"[T4] VERDICT: {results['T4']['verdict']}", flush=True)

def run_t5(d, results):
    """T-5: enable_thinking toggle renders without template errors."""
    prompt = "What is 2+2? Answer with only the number."
    recs = []
    for flag in (True, False):
        r = d.infer(f"t5-think-{int(flag)}", prompt, 48, chat_template="auto",
                    enable_thinking=flag)
        recs.append({"enable_thinking": flag, "ok": r.get("ok"), "error": r.get("error"),
                     "stop_reason": r.get("stop_reason"),
                     "prompt_tokens_sha": r.get("prompt_tokens_sha"),
                     "template_sha": r.get("template_sha"),
                     "n_prompt_tokens": r.get("n_prompt_tokens"),
                     "text": text_of(r)[:200]})
        print(f"[T5] enable_thinking={flag} ok={r.get('ok')} "
              f"err={r.get('error')} ptoks_sha={str(r.get('prompt_tokens_sha'))[:12]}", flush=True)
    both_ok = all(x["ok"] for x in recs)
    shas_differ = recs[0].get("prompt_tokens_sha") != recs[1].get("prompt_tokens_sha")
    results["T5"] = {"verdict": "PASS" if both_ok else "FAIL",
                     "both_render_ok": both_ok, "prompt_tokens_sha_differs": shas_differ,
                     "records": recs}
    print(f"[T5] VERDICT: {results['T5']['verdict']} shas_differ={shas_differ}", flush=True)

def run_t6(d, results):
    """T-6: same model+prompt+params+seed -> reproducible output."""
    prompt = ("A shop sells apples at $3 each. How much do 7 apples cost? "
              "Reply with only the number.")
    r1 = d.infer("t6-run1", prompt, 32, chat_template="auto")
    r2 = d.infer("t6-run2", prompt, 32, chat_template="auto")
    r3 = d.infer("t6-run3-raw", prompt, 32, chat_template="raw", stop_at_eog=False)
    r4 = d.infer("t6-run4-raw", prompt, 32, chat_template="raw", stop_at_eog=False)
    auto_same = (r1.get("fingerprint") == r2.get("fingerprint")
                 and r1.get("n_generated") == r2.get("n_generated"))
    raw_same = (r3.get("fingerprint") == r4.get("fingerprint")
                and r3.get("n_generated") == r4.get("n_generated"))
    results["T6"] = {"verdict": "PASS" if (auto_same and raw_same) else "FAIL",
                     "auto_reproducible": auto_same, "raw_reproducible": raw_same,
                     "auto_fp": r1.get("fingerprint", "")[:16], "auto_fp2": r2.get("fingerprint", "")[:16],
                     "raw_fp": r3.get("fingerprint", "")[:16], "raw_fp2": r4.get("fingerprint", "")[:16]}
    print(f"[T6] VERDICT: {results['T6']['verdict']} auto={auto_same} raw={raw_same}", flush=True)

# ------------------------------------------------------------------- main ----
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")   # e.g. "T2,T3"
    ap.add_argument("--driver", default=DRIVER)
    ap.add_argument("--out-name", default="w1_acceptance_results.json")
    ap.add_argument("--out", default=r"C:\Users\cyliu99\AppData\Local\hermes\cache\scratch\r11")
    args = ap.parse_args()
    only = set(x.strip().upper() for x in args.only.split(",") if x.strip())

    with open(Q40, encoding="utf-8") as f: questions = json.load(f)
    if isinstance(questions, dict): questions = questions.get("questions", [])
    with open(BASE, encoding="utf-8") as f: baseline = json.load(f)

    os.makedirs(args.out, exist_ok=True)
    results = {"meta": {"driver": args.driver, "model": MODEL, "seed": SEED,
                        "temperature": TEMPERATURE, "ctx": CTX, "threads": THREADS,
                        "started": time.strftime("%Y-%m-%dT%H:%M:%S%z")}}

    d = DriverSession(args.driver)
    results["meta"]["ready"] = d.ready
    results["meta"]["load_s"] = round(d.load_s, 1)
    print(f"driver ready in {d.load_s:.1f}s | chat_template={d.ready.get('chat_template')} "
          f"tmpl_sha={str(d.ready.get('chat_template_sha256'))[:16]} "
          f"chars={d.ready.get('chat_template_chars')}", flush=True)

    try:
        if not only or "T1" in only:
            run_t1(d, questions, baseline, results)
        eog_str = ""
        if not only or "T2" in only:
            eog_str = run_t2(d, questions, results)
        if not only or "T3" in only:
            run_t3(d, results)
        if not only or "T4" in only:
            run_t4(d, results, eog_str)
        if not only or "T5" in only:
            run_t5(d, results)
        if not only or "T6" in only:
            run_t6(d, results)
    finally:
        d.close()

    verdicts = {k: v.get("verdict") for k, v in results.items() if isinstance(v, dict) and "verdict" in v}
    results["summary"] = {"verdicts": verdicts,
                          "all_pass": all(v == "PASS" for v in verdicts.values()) and len(verdicts) > 0,
                          "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    outp = os.path.join(args.out, args.out_name)
    with open(outp, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=1)
    print("\n=== SUMMARY ===")
    for k, v in verdicts.items(): print(f"  {k}: {v}")
    print(f"WROTE {outp}")

if __name__ == "__main__":
    main()
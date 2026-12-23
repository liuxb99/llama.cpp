#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
R11 W1 T-1 re-baseline: run the FINAL verified R10 driver (build-r10-r2,
G-R-2 evidence, build_hash 2f638278..., source == 97431bd8a) over the 40-question
set in raw mode and record per-question fingerprint / n_generated / text.

Why: baseline40.json (2026-12-22 16:10, build_hash 9549e741...) predates commit
f46423db6 "MTP block decode folded into inference fingerprint" (20:18). The
current driver appends the MTP-step sha to `fingerprint`, so no existing binary
can reproduce the frozen baseline's fingerprint even with bit-identical logits.
This reference regenerates the fingerprint under the CURRENT (final R10)
definition; T-1 then compares R11 raw-mode against it.

Output: r10_reference_40.json next to this script.
"""
import json, os, subprocess, sys, threading, time

DRIVER = r"D:\AI-llama-cpp\llama-wl-r10-driver\build-r10-r2\bin\wl-driver.exe"
MODEL  = r"D:\GGUF\Qwen4-35B-A3B-UD-IQ4_XS\Qwen4-35B-A3B-abliterated-UD-IQ4_XS-00001-of-00002.gguf"
Q40    = r"D:\AI-llama-cpp\llama-wl-r10-effect\weightlab\r10\experiments\real-model-effect\questions_40.json"
OUT    = os.path.join(os.path.dirname(os.path.abspath(__file__)), "r10_reference_40.json")
SEED, TEMPERATURE, CTX, THREADS = 1337, 0.0, 4096, 8


class DriverSession:
    def __init__(self):
        self.cmd = [DRIVER, "--model", MODEL, "--edit-profile", "cpu-safe",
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

    def infer(self, request_id, prompt, n_predict):
        return self.send({"op": "engine.infer", "prompt": prompt, "n_predict": n_predict,
                          "seed": SEED, "temperature": TEMPERATURE, "reset": True,
                          "request_id": request_id})

    def close(self):
        try: self.proc.stdin.close()
        except Exception: pass
        try: self.proc.wait(timeout=30)
        except Exception: self.proc.kill()


def main():
    questions = json.load(open(Q40, encoding="utf-8"))
    d = DriverSession()
    print(f"[ref] driver ready in {d.load_s:.0f}s build_hash={d.ready.get('build_hash','?')[:16]}", flush=True)
    results = []
    try:
        for q in questions:
            t0 = time.time()
            r = d.infer("ref-" + q["id"], q["prompt"], q["n_predict"])
            dt = time.time() - t0
            rec = {"id": q["id"], "category": q.get("category"), "ok": bool(r.get("ok"))}
            if r.get("ok"):
                rec.update({"fingerprint": r["fingerprint"],
                            "n_generated": r["n_generated"],
                            "text": "".join(r.get("pieces", []))})
            else:
                rec["error"] = r.get("error")
            rec["s"] = round(dt, 1)
            results.append(rec)
            print(f"[ref] {q['id']:4s} ok={rec['ok']} fp={rec.get('fingerprint','?')[:16]} "
                  f"n={rec.get('n_generated')} ({dt:.0f}s)", flush=True)
    finally:
        d.close()
    out = {"meta": {"driver": DRIVER, "model": MODEL, "seed": SEED, "temperature": TEMPERATURE,
                    "ctx": CTX, "threads": THREADS, "edit_profile": "cpu-safe",
                    "ready_build_hash": d.ready.get("build_hash"),
                    "load_s": round(d.load_s, 1),
                    "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                    "purpose": "T-1 re-baseline reference under final-R10 fingerprint definition"},
           "results": results}
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    n_ok = sum(1 for r in results if r["ok"])
    print(f"[ref] DONE {n_ok}/{len(results)} ok -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
W3 P1 — dual-split baseline eval (W3_SPEC.md §2).

Runs the 40-question dev set + 20-question heldout set through the R11 driver
with rme_harness scoring (12 verifier kinds), and writes w3_baseline.json.
This is the reference for every P3 tuning round: the anti-overfit gate G1/G2
compares candidate rounds against these per-split pass counts.

Reuses rme_harness (score/run_questions/DriverSession) from the r10-effect
repo; only the DRIVER constant is re-pointed at the R11 build.

Usage:  python w3_eval.py [--out DIR] [--only dev|heldout|all]
"""
import argparse, hashlib, json, os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
RME_DIR = r"D:\AI-llama-cpp\llama-wl-r10-effect\weightlab\r10\experiments\real-model-effect"
Q40 = os.path.join(RME_DIR, "questions_40.json")
QHO = os.path.join(RME_DIR, "questions_heldout.json")
REPO = r"D:\AI-llama-cpp\llama-wl-r11-driver"
R11_DRIVER = r"D:\AI-llama-cpp\llama-wl-r11-driver\build-r11\bin\wl-driver.exe"

sys.path.insert(0, RME_DIR)
import rme_harness  # noqa: E402
rme_harness.DRIVER = R11_DRIVER  # rme_harness defaults to the R10 build


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(1 << 24)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _git_head(repo):
    for g in ("git", r"C:\Program Files\Git\cmd\git.exe"):
        try:
            r = subprocess.run([g, "-C", repo, "log", "--oneline", "-1"],
                               capture_output=True, text=True)
            if r.returncode == 0 and r.stdout.strip():
                return r.stdout.strip()
        except OSError:
            continue
    return "git-unavailable"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=r"D:\tmp_probe3\w3")
    ap.add_argument("--only", choices=["dev", "heldout", "all"], default="all")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    ev = {"meta": {
        "driver": R11_DRIVER,
        "binary_sha256": _sha256_file(R11_DRIVER),
        "git_head": _git_head(REPO),
        "seed": rme_harness.SEED, "temperature": rme_harness.TEMPERATURE,
        "ctx": rme_harness.CTX, "threads": rme_harness.THREADS,
        "q40": Q40, "heldout": QHO,
        "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }, "splits": {}}
    print("meta:", json.dumps(ev["meta"], indent=1), flush=True)

    sess = rme_harness.DriverSession()
    print(f"driver ready in {sess.load_s:.1f}s", flush=True)
    try:
        for split, qpath in (("dev", Q40), ("heldout", QHO)):
            if a.only not in ("all", split):
                continue
            questions = json.load(open(qpath, encoding="utf-8"))
            t0 = time.time()
            res = rme_harness.run_questions(sess, questions, f"w3-baseline-{split}", a.out)
            npass = sum(1 for r in res if r.get("score"))
            ev["splits"][split] = {
                "n": len(res), "pass": npass,
                "fail_ids": [r["id"] for r in res if not r.get("score")],
                "seconds": round(time.time() - t0, 1), "results": res,
            }
            print(f"SPLIT {split}: {npass}/{len(res)} pass "
                  f"({ev['splits'][split]['seconds']}s) fails={ev['splits'][split]['fail_ids']}",
                  flush=True)
    finally:
        try:
            sess.proc.stdin.close()
        except Exception:
            pass

    out = os.path.join(a.out, "w3_baseline.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(ev, f, ensure_ascii=False, indent=1)
    print("WROTE", out, flush=True)


if __name__ == "__main__":
    main()
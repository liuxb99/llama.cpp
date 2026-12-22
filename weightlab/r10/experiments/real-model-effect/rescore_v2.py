#!/usr/bin/env python3
"""R10 effect-matrix rescore v2 — repair compile-flake verdicts with fixed tool env.

The 2026-12-22 matrix run scored C++/Rust compile verifiers while the Hermes
shell PATH carried a git-bundle mingw64/bin ahead of C:\\msys64\\ucrt64\\bin;
cc1plus loaded the wrong libgcc/libzstd DLLs and failed silently (rc=1, empty
stderr), so CC1-3 (and any rustc compile) verdicts are environment artifacts.
rme_harness._tool_env() now prepends the ucrt64 bin. This script re-runs ONLY
the verifiers whose saved detail matches a compile-failure pattern; every
other verdict is kept as-is (non-compile verifier logic unchanged).

Writes <name>_v2.json per variant + matrix_summary_v2.json. Originals kept.
"""
import glob
import importlib.util
import json
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")

spec = importlib.util.spec_from_file_location("rh_v2", os.path.join(HERE, "rme_harness.py"))
H = importlib.util.module_from_spec(spec)
spec.loader.exec_module(H)

COMPILE_FLAKE = re.compile(r"(g\+\+|rustc|go)\s+compile failed rc=\d+:?\s*$|compile failed rc=1:\s*$", re.I)


def needs_rescore(detail, raw=""):
    d = (detail or "").strip()
    if not d:
        return False
    # empty-error compile failures (env artifacts), but NOT real compile errors
    # (those carry a message after the colon)
    if "compile failed" in d.lower():
        tail = d.split(":", 1)[-1].strip() if ":" in d else ""
        return tail == "" or tail.startswith("rc=")
    # silent non-zero test-exit (e.g. 0xC0000022 DLL-load flake under load):
    # a genuine assert failure prints a message, so empty raw => retryable
    m = re.match(r"(?:cpp|rustc) test exit=(-?\d+)$", d)
    if m and m.group(1) != "0" and not (raw or "").strip():
        return True
    return False


def main():
    with open(os.path.join(HERE, "questions_40.json"), encoding="utf-8") as f:
        questions = json.load(f)
    qmap = {q["id"]: q for q in questions}
    with open(os.path.join(RES, "baseline40_rescored.json"), encoding="utf-8") as f:
        base = {r["id"]: r for r in json.load(f)["results"]}
    base_ok = {qid: r.get("score_rescored", r.get("score")) for qid, r in base.items()}
    base_score = sum(base_ok.values())

    files = sorted(glob.glob(os.path.join(RES, "edit_matrix_*.json")) +
                   glob.glob(os.path.join(RES, "edit_r1_expert.json")))
    summary = []
    for path in files:
        name = os.path.basename(path)[:-5]
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        results = data.get("results", [])
        if not results or not str(results[0].get("id", "")).strip():
            print(f"SKIP {name}: no results", flush=True)
            continue
        # pilot-set files (5 old ids) are not part of the 40q matrix
        ids = {r["id"] for r in results}
        if not ids & set(qmap):
            print(f"SKIP {name}: not 40q set (ids={sorted(ids)[:5]})", flush=True)
            continue
        n_rescored = 0
        t0 = time.time()
        for r in results:
            old_detail = r.get("verifier_detail_rescored") or r.get("verifier_detail") or ""
            raw = r.get("verifier_raw") or r.get("verifier_raw_rescored") or ""
            if r.get("score_rescored") and not needs_rescore(old_detail, raw):
                continue  # passing verdicts kept
            if not needs_rescore(old_detail, raw):
                continue  # genuine failure (empty response, wrong answer): kept
            q = qmap.get(r["id"])
            if q is None:
                continue
            ok, detail, _ = H.score(q, r["response"])
            r["score_rescored_v2"] = ok
            r["verifier_detail_rescored_v2"] = detail
            r["score_rescored"] = ok  # promote repaired verdict
            r["verifier_detail_rescored"] = detail
            n_rescored += 1
            print(f"  [{name}] {r['id']}: {ok} {detail[:80]}", flush=True)
        n_correct = sum(1 for r in results
                        if r.get("score_rescored", r.get("score")))
        improved, regressed = [], []
        for r in results:
            qid = r["id"]
            if qid not in base_ok:
                continue
            b_ok = base_ok[qid]
            v_ok = r.get("score_rescored", r.get("score"))
            if (not b_ok) and v_ok:
                improved.append(qid)
            elif b_ok and (not v_ok):
                regressed.append(qid)
        out = os.path.join(RES, name + "_v2.json")
        with open(out, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=1)
        entry = {
            "file": name,
            "edit": data.get("edit", {}),
            "rescored_count": n_rescored,
            "correct_rescored_v2": n_correct,
            "n": len(results),
            "improved": improved,
            "regressed": regressed,
            "net": len(improved) - len(regressed),
            "wall_s": round(time.time() - t0, 1),
        }
        summary.append(entry)
        print(f"{name}: {n_correct}/40 (re-rescored {n_rescored}) net={entry['net']} "
              f"imp={improved} reg={regressed} ({entry['wall_s']}s)", flush=True)

    out = os.path.join(RES, "matrix_summary_v2.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"baseline_rescored": base_score, "baseline_file": "baseline40_rescored.json",
                   "harness_fix": "_tool_env() prepends C:\\msys64\\ucrt64\\bin (git-bundle DLL shadow repair)",
                   "variants": summary}, f, ensure_ascii=False, indent=1)
    print(f"\nWROTE {out}", flush=True)


if __name__ == "__main__":
    main()
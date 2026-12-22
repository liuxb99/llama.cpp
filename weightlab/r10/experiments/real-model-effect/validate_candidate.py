"""Candidate validation: repeat N times, fresh driver session each time,
apply payload -> run held-out 20q -> rescore -> memory.clear.
Compares against results/heldout_baseline.json (unmodified model).

Usage: python validate_candidate.py --payload payloads/mx_router_a0.25.bin \
           --tensor blk.20.ffn_gate_inp.weight --repeat 3 [--tag cand_x]
"""
import argparse, importlib.util, json, os, statistics, time

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
spec = importlib.util.spec_from_file_location("rh_cand", os.path.join(HERE, "rme_harness.py"))
H = importlib.util.module_from_spec(spec)
spec.loader.exec_module(H)

HELDOUT_BASE = "results/heldout_baseline.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--payload", required=True)
    ap.add_argument("--tensor", required=True)
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--tag", default="cand")
    ap.add_argument("--questions", default="questions_heldout.json")
    args = ap.parse_args()

    with open(args.questions, encoding="utf-8") as f:
        questions = json.load(f)
    with open(HELDOUT_BASE, encoding="utf-8") as f:
        hb = {r["id"]: r for r in json.load(f)["results"]}

    runs = []
    for k in range(args.repeat):
        session = H.DriverSession()
        t0 = time.time()
        ap_resp = session.send({"op": "weights.apply_full", "tensor": args.tensor,
                                "file": args.payload, "request_id": f"cand-apply-{args.tag}-{k}"})
        assert ap_resp.get("ok"), f"apply_full failed: {ap_resp}"
        results = H.run_questions(session, questions, f"cand_{args.tag}_r{k}",
                                  os.path.join(HERE, "results"))
        n = 0
        improved, regressed = [], []
        for r in results:
            qmap = {q["id"]: q for q in questions}
            ok, detail, _ = H.score(qmap[r["id"]], r["response"])
            r["score_rescored"] = ok
            r["verifier_detail_rescored"] = detail
            n += ok
            b_ok = hb[r["id"]].get("score_rescored", hb[r["id"]]["score"])
            if (not b_ok) and ok: improved.append(r["id"])
            elif b_ok and (not ok): regressed.append(r["id"])
        clr = session.send({"op": "memory.clear", "request_id": f"cand-clear-{args.tag}-{k}"})
        session.close()
        runs.append({"repeat": k, "correct": n, "n": len(results),
                     "improved": improved, "regressed": regressed,
                     "wall_s": round(time.time() - t0, 1),
                     "clear_ok": clr.get("ok", False)})
        print(f"CAND {args.tag} repeat {k}: {n}/{len(results)} "
              f"imp={improved} reg={regressed} ({time.time()-t0:.0f}s)", flush=True)

    scores = [r["correct"] for r in runs]
    base_n = sum(1 for r in hb.values() if r.get("score_rescored", r["score"]))
    summary = {
        "tag": args.tag, "payload": args.payload, "tensor": args.tensor,
        "heldout_baseline": base_n,
        "repeat_scores": scores,
        "mean": round(statistics.mean(scores), 2),
        "stdev": round(statistics.pstdev(scores), 2) if len(scores) > 1 else 0.0,
        "all_improved": sorted(set().union(*[set(r["improved"]) for r in runs])) if runs else [],
        "all_regressed": sorted(set().union(*[set(r["regressed"]) for r in runs])) if runs else [],
        "repeats_agree": len(set(scores)) == 1,
    }
    out = os.path.join(HERE, "results", f"cand_validation_{args.tag}.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "runs": runs}, f, indent=1, ensure_ascii=False)
    print(f"CAND_SUMMARY {args.tag}: base={base_n} scores={scores} mean={summary['mean']} "
          f"agree={summary['repeats_agree']} -> {out}", flush=True)


if __name__ == "__main__":
    main()
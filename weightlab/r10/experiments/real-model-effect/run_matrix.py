"""R10 real-effect experiment matrix: Router / Attention / Shared x alpha {0.25, 0.5, 1.0}.

Single driver session; per group: build alpha-mix payload -> weights.apply_full ->
run 40q -> memory.clear -> residue spot-check (2 questions vs baseline fingerprints).
Writes results/edit_matrix_<cat>_a<alpha>.json + results/matrix_summary.json.

Usage: python run_matrix.py [--only router] [--questions questions_40.json]
"""
import argparse, importlib.util, json, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
spec = importlib.util.spec_from_file_location("rh_matrix", os.path.join(HERE, "rme_harness.py"))
H = importlib.util.module_from_spec(spec)
spec.loader.exec_module(H)

BASELINE_RES = "results/baseline40_rescored.json"

# category -> (tensor, src_row, dst_row); layer choice: mid-network, non-blind
# (router/shared exist on every layer; attention layers are blk.3,7,...,39,40)
GROUPS = [
    ("router",    "blk.20.ffn_gate_inp.weight",  199, 7),
    ("attention", "blk.19.attn_q.weight",        199, 7),
    ("shared",    "blk.20.ffn_gate_shexp.weight", 199, 7),
]
ALPHAS = [0.25, 0.5, 1.0]
SPOT_IDS = ["MD1", "ID1"]  # residue spot-check: one math + one instruction (baseline FAILs)


def score_offline(questions, results):
    qmap = {q["id"]: q for q in questions}
    n = 0
    for r in results:
        ok, detail, _ = H.score(qmap[r["id"]], r["response"])
        r["score_rescored"] = ok
        r["verifier_detail_rescored"] = detail
        n += ok
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None, help="run only this category")
    ap.add_argument("--questions", default="questions_40.json")
    args = ap.parse_args()

    with open(args.questions, encoding="utf-8") as f:
        questions = json.load(f)
    with open(BASELINE_RES, encoding="utf-8") as f:
        base = {r["id"]: r for r in json.load(f)["results"]}

    session = H.DriverSession()
    print(f"driver ready in {session.load_s:.1f}s build={session.ready.get('build_hash')}", flush=True)

    matrix = []
    try:
        for cat, tensor, src, dst in GROUPS:
            if args.only and cat != args.only:
                continue
            for alpha in ALPHAS:
                t0 = time.time()
                aslug = f"_a{alpha:g}"
                payload = os.path.join(HERE, "payloads", f"mx_{cat}_rt{src}to{dst}{aslug}.bin")
                info = H.make_expert_transplant_payload(src, dst, payload,
                                                        tensor=tensor, alpha=alpha)
                ap_resp = session.send({"op": "weights.apply_full", "tensor": tensor,
                                        "file": payload, "request_id": f"mx-apply-{cat}-{alpha:g}"})
                assert ap_resp.get("ok"), f"apply_full failed: {ap_resp}"
                phase = f"edit_{cat}_a{alpha:g}"
                results = H.run_questions(session, questions, phase, os.path.join(HERE, "results"))
                n_correct = score_offline(questions, results)
                # per-question comparison vs frozen baseline
                improved, regressed = [], []
                for r in results:
                    b_ok = base[r["id"]].get("score_rescored", base[r["id"]]["score"])
                    if (not b_ok) and r["score_rescored"]: improved.append(r["id"])
                    elif b_ok and (not r["score_rescored"]): regressed.append(r["id"])
                nan_inf = [r["id"] for r in results if r.get("logits_nan") or r.get("logits_inf")]
                # restore + residue spot-check
                clr = session.send({"op": "memory.clear", "request_id": f"mx-clear-{cat}-{alpha:g}"})
                spot = [q for q in questions if q["id"] in SPOT_IDS]
                spot_res = H.run_questions(session, spot, f"spot_{cat}_a{alpha:g}",
                                           os.path.join(HERE, "results"))
                spot_ok = all(r["fingerprint"] == base[r["id"]]["fingerprint"] for r in spot_res)
                entry = {
                    "cat": cat, "alpha": alpha, "tensor": tensor,
                    "src_row": src, "dst_row": dst,
                    "payload_sha256": info["payload_sha256"],
                    "mix_mode": info["mix_mode"], "tensor_type": info["tensor_type"],
                    "correct_rescored": n_correct, "n": len(results),
                    "improved": improved, "regressed": regressed,
                    "net": len(improved) - len(regressed),
                    "nan_inf": nan_inf,
                    "residue_spotcheck_pass": spot_ok,
                    "wall_total_s": round(time.time() - t0, 1),
                }
                matrix.append(entry)
                out = os.path.join(HERE, "results", f"edit_matrix_{cat}_a{alpha:g}.json")
                with open(out, "w", encoding="utf-8") as f:
                    json.dump({"meta": {"build_hash": session.ready.get("build_hash"),
                                        "clear_response": clr},
                               "edit": info, "results": results}, f, indent=1, ensure_ascii=False)
                with open(os.path.join(HERE, "results", "matrix_summary.json"), "w",
                          encoding="utf-8") as f:
                    json.dump(matrix, f, indent=1, ensure_ascii=False)
                print(f"MATRIX {cat} a={alpha:g}: {n_correct}/40 net={entry['net']:+d} "
                      f"imp={improved} reg={regressed} nan/inf={nan_inf} "
                      f"residue={'OK' if spot_ok else 'FAIL'} ({time.time()-t0:.0f}s)", flush=True)
    finally:
        session.close()
    print("MATRIX_DONE", flush=True)


if __name__ == "__main__":
    main()
#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
W3 P2 — error attribution (W3_SPEC.md §3).

Inputs : w3_baseline.json (P1 output) + questions_40.json / questions_heldout.json
Process: re-run each FAILED question (plus per-category PASS controls) through the
         R11 driver with trace.routing armed; teacher-force the generation through
         engine.score for per-token logp; compute:
           - per-layer expert histograms on generated vs prompt tokens (JS divergence)
           - per (layer, expert) fail-vs-control routing frequency (candidate ranking)
           - low-logp divergence tokens and the experts routed there
Output : w3_attribution.json — ranked (layer, expert, tensor) candidates for P3.

Usage:  python w3_attribution.py --baseline D:\\tmp_probe3\\w3\\w3_baseline.json
                                 [--out D:\\tmp_probe3\\w3\\w3_attribution.json]
                                 [--max-controls 2]
"""
import argparse, json, math, os, sys, time
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
RME_DIR = r"D:\AI-llama-cpp\llama-wl-r10-effect\weightlab\r10\experiments\real-model-effect"
Q40 = os.path.join(RME_DIR, "questions_40.json")
QHO = os.path.join(RME_DIR, "questions_heldout.json")
R11_DRIVER = r"D:\AI-llama-cpp\llama-wl-r11-driver\build-r11\bin\wl-driver.exe"

sys.path.insert(0, RME_DIR)
import rme_harness  # noqa: E402
rme_harness.DRIVER = R11_DRIVER


def js_divergence(p, q):
    """Jensen-Shannon divergence between two Counter-derived distributions."""
    keys = set(p) | set(q)
    tp = sum(p.values()) or 1
    tq = sum(q.values()) or 1
    m = {}
    for k in keys:
        pk, qk = p[k] / tp, q[k] / tq
        m[k] = 0.5 * (pk + qk)
    tm = sum(m.values()) or 1
    def kl(a, b):
        s = 0.0
        for k in keys:
            ak, bk = a[k] / (sum(a.values()) or 1), b[k] / (sum(b.values()) or 1)
            if ak > 0:
                s += ak * math.log(ak / bk)
        return s
    return 0.5 * (kl(p, m) + kl(q, m)) / math.log(2) if tm else 0.0


def parse_jsonl(path):
    recs = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                recs.append(json.loads(line))
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--max-controls", type=int, default=2)
    a = ap.parse_args()
    out_path = a.out or os.path.join(os.path.dirname(a.baseline), "w3_attribution.json")
    trace_dir = os.path.join(os.path.dirname(a.baseline), "w3_attr_traces")
    os.makedirs(trace_dir, exist_ok=True)

    base = json.load(open(a.baseline, encoding="utf-8"))
    qmap = {}
    for qp in (Q40, QHO):
        for q in json.load(open(qp, encoding="utf-8")):
            qmap[q["id"]] = q

    targets, controls = [], defaultdict(list)
    for split, sp in base["splits"].items():
        for r in sp["results"]:
            if not r.get("score"):
                targets.append((split, r["id"]))
            else:
                cat = qmap[r["id"]].get("category", "?")
                if len(controls[cat]) < a.max_controls:
                    controls[cat].append((split, r["id"]))
    ctrl_list = [c for v in controls.values() for c in v]
    print(f"targets(fail)={len(targets)} controls(pass)={len(ctrl_list)}", flush=True)

    sess = rme_harness.DriverSession()
    print(f"driver ready in {sess.load_s:.1f}s", flush=True)
    ev = {"meta": {"driver": R11_DRIVER, "baseline": a.baseline,
                   "n_targets": len(targets), "n_controls": len(ctrl_list)},
          "per_question": [], "layer_ranking": [], "expert_candidates": []}
    try:
        for group, items in (("fail", targets), ("control", ctrl_list)):
            for split, qid in items:
                q = qmap[qid]
                t0 = time.time()
                # 1) trace-armed inference
                rpath = os.path.join(trace_dir, f"{group}_{qid}_routing.jsonl")
                arm = sess.send({"op": "trace.routing", "out": rpath})
                if not (arm.get("ok") and arm.get("armed")):
                    print(f"[{group}] {qid} ARM FAIL {arm}", flush=True)
                    continue
                n_pred = q.get("n_predict") or max(64, min(256, 4 * (q.get("max_tokens") or 128)))
                r = sess.infer(q["prompt"], n_pred, f"w3-attr-{group}-{qid}")
                text = "".join(r.get("pieces", []))
                gen_tokens = r.get("tokens", [])
                n_prompt = r.get("n_prompt_tokens") or len(r.get("prompt_tokens", []))
                tf = r.get("trace_flush", {})
                ok, detail, _ = rme_harness.score(q, text)
                rec = {"split": split, "id": qid, "group": group, "category": q.get("category"),
                       "score": ok, "baseline_score": next(
                           (x.get("score") for x in base["splits"][split]["results"]
                            if x["id"] == qid), None),
                       "determinism_ok": (ok == next(
                           (x.get("score") for x in base["splits"][split]["results"]
                            if x["id"] == qid), None)),
                       "n_generated": r.get("n_generated"), "n_prompt_tokens": n_prompt,
                       "trace_n_captures": tf.get("n_captures"), "wall_s": round(time.time() - t0, 1)}
                # 2) per-token logp via teacher-forced engine.score
                try:
                    sc = sess.send({"op": "engine.score", "prompt": q["prompt"],
                                    "continuation_tokens": gen_tokens, "reset": True})
                    logps = sc.get("logp", [])
                    rec["n_logp"] = len(logps)
                    if logps:
                        mean_lp = sum(logps) / len(logps)
                        lo = sorted(range(len(logps)), key=lambda i: logps[i])[:max(3, len(logps) // 5)]
                        rec["logp_mean"] = round(mean_lp, 4)
                        rec["low_logp_token_idx"] = sorted(lo)
                        rec["low_logp_values"] = [round(logps[i], 4) for i in sorted(lo)]
                except Exception as e:
                    rec["score_err"] = str(e)[:120]
                # 3) routing attribution: generated vs prompt-token expert histograms
                if tf.get("routing_jsonl") and os.path.exists(tf["routing_jsonl"]):
                    recs = parse_jsonl(tf["routing_jsonl"])
                    gen_hist, prompt_hist = defaultdict(Counter), defaultdict(Counter)
                    div_tok_experts = defaultdict(list)  # tok_idx -> [(layer, expert)]
                    low_set = set(rec.get("low_logp_token_idx", []))
                    for x in recs:
                        il, ti, topk = x["layer"], x["tok_idx"], x.get("topk", [])
                        h = gen_hist[il] if ti >= n_prompt else prompt_hist[il]
                        for e in topk:
                            h[e] += 1
                        if ti - n_prompt in low_set:
                            for e in topk:
                                div_tok_experts[ti - n_prompt].append((il, e))
                    layers = sorted(gen_hist)
                    per_layer_js = {}
                    for il in layers:
                        try:
                            per_layer_js[il] = round(js_divergence(gen_hist[il], prompt_hist[il]), 4)
                        except Exception:
                            per_layer_js[il] = None
                    top_layers = sorted((l for l in layers if per_layer_js.get(l) is not None),
                                        key=lambda l: -per_layer_js[l])[:8]
                    rec["layers_captured"] = len(layers)
                    rec["per_layer_js_top"] = {l: per_layer_js[l] for l in top_layers}
                    rec["divergence_token_experts"] = {
                        str(k): v[:40] for k, v in sorted(div_tok_experts.items())[:10]}
                    # expert candidate ranking (fail vs control handled in aggregation)
                    for il in layers:
                        for e, c in gen_hist[il].items():
                            rec.setdefault("expert_freq", {})[f"{il}:{e}"] = c
                ev["per_question"].append(rec)
                print(f"[{group}] {qid} score={ok} det={rec['determinism_ok']} "
                      f"gen={rec['n_generated']} js_top={rec.get('per_layer_js_top', {})} "
                      f"({rec['wall_s']}s)", flush=True)

        # aggregate: expert candidates = routed-at-fail frequency minus routed-at-control
        fail_freq, ctrl_freq = Counter(), Counter()
        for rec in ev["per_question"]:
            tgt = fail_freq if rec["group"] == "fail" else ctrl_freq
            for k, c in rec.get("expert_freq", {}).items():
                tgt[k] += c
        nf = max(1, sum(1 for r in ev["per_question"] if r["group"] == "fail"))
        nc = max(1, sum(1 for r in ev["per_question"] if r["group"] == "control"))
        cand = []
        for k in set(fail_freq) | set(ctrl_freq):
            ff, cf = fail_freq[k] / nf, ctrl_freq[k] / nc
            cand.append({"layer_expert": k, "fail_rate": round(ff, 3),
                         "ctrl_rate": round(cf, 3), "delta": round(ff - cf, 3)})
        cand.sort(key=lambda x: -abs(x["delta"]))
        ev["expert_candidates"] = cand[:60]
        lay = Counter()
        for c in ev["expert_candidates"][:20]:
            lay[c["layer_expert"].split(":")[0]] += 1
        ev["layer_ranking"] = [{"layer": k, "n_candidates": v} for k, v in lay.most_common(10)]
    finally:
        try:
            sess.proc.stdin.close()
        except Exception:
            pass

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(ev, f, ensure_ascii=False, indent=1)
    print("WROTE", out_path, flush=True)
    print("top candidates:", json.dumps(ev["expert_candidates"][:10], indent=1), flush=True)


if __name__ == "__main__":
    main()
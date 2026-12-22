"""Row-similarity analysis for non-blind row-pair selection.
For each target tensor (router/attention/shared), compute cosine similarity
of row 199 vs all rows; report most-similar (gentle) and least-similar (aggressive) pairs.
Writes results/row_similarity.json.
"""
import json, os, sys, time
sys.path.insert(0, "D:/AI-Design/llama.cpp/gguf-py")
import numpy as np
from gguf import GGUFReader

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
SHARDS = ["D:/GGUF/Qwen4-35B-A3B-UD-IQ4_XS/",]
import glob
shards = sorted(glob.glob("D:/GGUF/Qwen4-35B-A3B-UD-IQ4_XS/*-0000*.gguf"))

TARGETS = {
    "router":    "blk.20.ffn_gate_inp.weight",
    "attention": "blk.19.attn_q.weight",
    "shared":    "blk.20.ffn_gate_shexp.weight",
}

def find_tensor(name):
    for sh in shards:
        t0 = time.time()
        print(f"reading {os.path.basename(sh)} ...", flush=True)
        r = GGUFReader(sh)
        for t in r.tensors:
            if t.name == name:
                print(f"  found {name} in {os.path.basename(sh)} ({time.time()-t0:.0f}s)", flush=True)
                return t
        del r
    return None

out = {}
for cat, name in TARGETS.items():
    t = find_tensor(name)
    if t is None:
        out[cat] = {"tensor": name, "error": "not found"}
        continue
    data = np.asarray(t.parts[0]).astype(np.float32)  # F32 router / dequant Q8 handled below
    # Q8_0 tensors come as raw blocks; use gguf quants dequant for similarity
    if t.tensor_type.name != "F32":
        from gguf.quants import dequantize
        data = dequantize(np.asarray(t.parts[0]), t.tensor_type).astype(np.float32)
    shape = t.shape  # (rows, cols) or (rows, cols, n_experts)
    if len(shape) == 3:
        data = data.reshape(shape[0], -1)  # flatten expert dims per row
    rows = data.shape[0]
    ref = data[199]
    nref = np.linalg.norm(ref) + 1e-12
    sims = (data @ ref) / (nref * (np.linalg.norm(data, axis=1) + 1e-12))
    order = np.argsort(-sims)
    out[cat] = {
        "tensor": name, "shape": list(shape), "rows": rows,
        "dst_row": 199,
        "sim_199_to_7": round(float(sims[7]), 4),
        "top5_similar": [[int(i), round(float(sims[i]), 4)] for i in order[:5]],
        "bottom5_dissimilar": [[int(i), round(float(sims[i]), 4)] for i in order[-5:]],
        "mean_sim": round(float(sims.mean()), 4),
    }
    print(f"{cat}: sim(199,7)={out[cat]['sim_199_to_7']} top={out[cat]['top5_similar'][:3]} "
          f"bottom={out[cat]['bottom5_dissimilar'][-3:]} mean={out[cat]['mean_sim']}", flush=True)

with open("results/row_similarity.json", "w", encoding="utf-8") as f:
    json.dump(out, f, indent=1)
print("ROW_SIM_DONE", flush=True)
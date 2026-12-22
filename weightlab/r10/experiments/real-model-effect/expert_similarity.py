"""Expert-level similarity analysis (directive item 4, round 2 prep).
Router tensor blk.20.ffn_gate_inp.weight: GGML stores column-major [2048,256];
gguf-py .data is (256, 2048) with ROW = one expert's full routing vector
(2048 floats = 8192B contiguous in file). This is the correct unit for the
next round's 8192B expert-vector transplants.
Computes: cosine sim of expert 199 vs all experts, top/bottom pairs,
per-expert norms (routing-frequency proxy), and sim(199,7) for reference.
Writes results/expert_similarity_router.json.
"""
import json, os, sys, time
sys.path.insert(0, "D:/AI-Design/llama.cpp/gguf-py")
import numpy as np
from gguf import GGUFReader

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
SHARD1 = "D:/GGUF/Qwen4-35B-A3B-UD-IQ4_XS/Qwen4-35B-A3B-abliterated-UD-IQ4_XS-00001-of-00002.gguf"
SHARD2 = "D:/GGUF/Qwen4-35B-A3B-UD-IQ4_XS/Qwen4-35B-A3B-abliterated-UD-IQ4_XS-00002-of-00002.gguf"
TARGET = "blk.20.ffn_gate_inp.weight"

t0 = time.time()
found = None
for sh in (SHARD1, SHARD2):
    print(f"reading {os.path.basename(sh)} ...", flush=True)
    r = GGUFReader(sh)
    for t in r.tensors:
        if t.name == TARGET:
            found = (sh, t)
            break
    if found:
        break
    del r
if not found:
    print("NOT FOUND", flush=True)
    sys.exit(1)
sh, t = found
print(f"found {t.name} in {os.path.basename(sh)} shape={t.shape} type={t.tensor_type} ({time.time()-t0:.0f}s)", flush=True)
data = np.asarray(t.data).astype(np.float32)  # (256, 2048): row = expert
assert data.shape == (256, 2048), data.shape

norms = np.linalg.norm(data, axis=1)
ref = data[199]
nref = np.linalg.norm(ref) + 1e-12
sims = (data @ ref) / (nref * (norms + 1e-12))
order = np.argsort(-sims)

out = {
    "tensor": t.name, "shard": os.path.basename(sh),
    "layout": "gguf-py .data (256 experts, 2048 hidden); row = expert routing vector (8192B contiguous)",
    "dst_expert": 199, "src_expert_old": 7,
    "sim_199_to_7": round(float(sims[7]), 4),
    "norm_199": round(float(norms[199]), 2),
    "norm_7": round(float(norms[7]), 2),
    "norm_stats": {"mean": round(float(norms.mean()), 2), "std": round(float(norms.std()), 2),
                   "min": [int(np.argmin(norms)), round(float(norms.min()), 2)],
                   "max": [int(np.argmax(norms)), round(float(norms.max()), 2)]},
    "top10_similar_to_199": [[int(i), round(float(sims[i]), 4), round(float(norms[i]), 1)] for i in order[:10]],
    "bottom10_dissimilar_to_199": [[int(i), round(float(sims[i]), 4), round(float(norms[i]), 1)] for i in order[-10:]],
    "top5_by_norm": [[int(i), round(float(norms[i]), 1), round(float(sims[i]), 4)] for i in np.argsort(-norms)[:5]],
    "sims_all": [round(float(s), 4) for s in sims],
}
with open("results/expert_similarity_router.json", "w", encoding="utf-8") as f:
    json.dump(out, f, indent=1)
print(f"sim(199,7)={out['sim_199_to_7']} norms 199/7={out['norm_199']}/{out['norm_7']}", flush=True)
print("top3:", out["top10_similar_to_199"][:3], flush=True)
print("EXPERT_SIM_DONE", flush=True)
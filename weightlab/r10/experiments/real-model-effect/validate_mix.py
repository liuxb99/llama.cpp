"""Validate alpha-mix payload generation for router/attention/shared.
Runs standalone (background-safe). Writes results/mix_payload_validation.json.
"""
import importlib.util, json, time, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
spec = importlib.util.spec_from_file_location("rh_val", os.path.join(HERE, "rme_harness.py"))
H = importlib.util.module_from_spec(spec); spec.loader.exec_module(H)

tensors = [
    ("blk.0.ffn_gate_inp.weight", "router", 199, 7),
    ("blk.3.attn_q.weight", "attention", 199, 7),
    ("blk.0.ffn_gate_shexp.weight", "shared", 199, 7),
]
results = []
for tname, cat, src, dst in tensors:
    for alpha in (0.0, 0.25, 0.5, 1.0):
        t0 = time.time()
        out = f"payloads/mix_{cat}_a{alpha:g}.bin"
        info = H.make_expert_transplant_payload(src, dst, out, tensor=tname, alpha=alpha)
        results.append({"cat": cat, "alpha": alpha, "mix_mode": info["mix_mode"],
                        "tensor_type": info["tensor_type"], "slice_bytes": info["slice_bytes"],
                        "payload_sha": info["payload_sha256"][:16]})
        print(f"{cat:10s} a={alpha:<4} {info['tensor_type']:22s} slice={info['slice_bytes']}B ({time.time()-t0:.0f}s)", flush=True)

sys.path.insert(0, H.GGUF_PY)
from gguf import GGUFReader
reader = GGUFReader(H.MODEL)
tens = {t.name: t for t in reader.tensors}
for tname, cat, src, dst in tensors:
    t = tens[tname]
    raw = bytes(t.data.tobytes())
    row_bytes = len(raw) // 2048
    orig_dst = raw[dst*row_bytes:(dst+1)*row_bytes]
    orig_src = raw[src*row_bytes:(src+1)*row_bytes]
    mix0 = open(f"payloads/mix_{cat}_a0.bin","rb").read()
    mix1 = open(f"payloads/mix_{cat}_a1.bin","rb").read()
    ok0 = mix0[dst*row_bytes:(dst+1)*row_bytes] == orig_dst
    ok1 = mix1[dst*row_bytes:(dst+1)*row_bytes] == orig_src
    print(f"REVERSIBILITY {cat}: a=0->orig_dst {ok0} | a=1->orig_src {ok1}", flush=True)
    results.append({"cat": cat, "reversibility_a0": ok0, "reversibility_a1": ok1})
with open("results/mix_payload_validation.json","w") as f:
    json.dump(results, f, indent=1)
print("MIX_VALIDATION_DONE", flush=True)
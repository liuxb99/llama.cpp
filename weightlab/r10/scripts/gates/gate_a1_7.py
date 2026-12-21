"""G-A1-7 — decode exactly one token, read engine.status (toy v2, WL9-22).

WL9-22: engine.status.kv_tokens reported 0 for a single cached token
(old code `(mem && p > 0) ? p+1 : 0`; fix `p >= 0 ? p+1 : 0`).

The driver's startup warmup decode (wl_driver.cpp main: `d.warmup()`) decodes
exactly one token into the default context -> the fresh state IS the
single-cached-token (p == 0) state. Scenarios (all logged to raw JSONL):
  S0 fresh context                -> exactly one cached token (warmup)
                                     -> kv_tokens == 1   [literal gate; old
                                     code reported 0 here]
  S1 1-token prompt + 1 decode   -> reset clears warmup; kv_tokens ==
                                     n_prompt + n_generated == 2 (p == 1)
  S2 multi-token prompt + 1 dec  -> kv_tokens == n_prompt + n_generated
  S3 memory.clear then status    -> p == -1 -> kv_tokens == 0

Verdict PASS iff: S0 kv_tokens==1; S1/S2 kv_tokens == n_prompt+n_generated
(and kv_after+1); S3 kv_tokens==0; every infer ok; driver exits 0.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from wl_session import WlSession, DRIVER_CPU, TOY_GGUF

EV = Path("D:/AI-llama-cpp/llama-wl-r10-driver/weightlab/r10/evidence-l1/G-A1-7")
RAW = EV / "raw"
RAW.mkdir(parents=True, exist_ok=True)

results = {"gate": "G-A1-7", "defect": "WL9-22", "scenarios": {}}

STATUS_KEYS = ("kv_tokens", "kv_before", "generation", "mem_private_bytes",
               "mem_working_set_bytes", "build_hash")


def status(s):
    r = s.op("engine.status")
    assert isinstance(r, dict) and r.get("op") == "engine.status", r
    return r


def brief(rec, keys):
    return {k: rec.get(k) for k in keys}


def run(name, prompt=None, n_predict=None, clear=False, ctx=None):
    log = RAW / f"{name}.jsonl"
    s = WlSession(DRIVER_CPU, TOY_GGUF, log_path=log, ctx=ctx, threads=2)
    rec = {"launch_args": s.args,
           "ready": brief(s.ready, ("build_hash", "n_tensors_discovered",
                                    "n_extra_tensors", "mtp", "gpu_devices",
                                    "n_ctx", "n_ctx_train"))}
    st0 = status(s)
    rec["status_fresh"] = brief(st0, STATUS_KEYS)
    if clear:
        c = s.op("memory.clear")
        rec["memory_clear"] = c
        st1 = status(s)
        rec["status_after_clear"] = brief(st1, STATUS_KEYS)
    else:
        st1 = st0
    if prompt is not None:
        inf = s.op("engine.infer", prompt=prompt, n_predict=n_predict,
                   seed=1337, temperature=0.0, reset=True)
        rec["infer"] = brief(inf, ("ok", "error", "n_prompt_tokens",
                                   "n_generated", "tokens", "pieces",
                                   "kv_before", "kv_after", "fingerprint",
                                   "ms_per_token")) if inf else None
        st2 = status(s)
        rec["status_after_infer"] = brief(st2, STATUS_KEYS)
    rc = s.quit()
    rec["exit_code"] = rc
    results["scenarios"][name] = rec
    print(f"[{name}] args={s.args}")
    print(f"[{name}] fresh kv_tokens={rec['status_fresh']['kv_tokens']}")
    if "status_after_clear" in rec:
        print(f"[{name}] after-clear kv_tokens={rec['status_after_clear']['kv_tokens']}")
    if "infer" in rec and rec["infer"]:
        i = rec["infer"]
        print(f"[{name}] infer ok={i.get('ok')} err={i.get('error')} "
              f"n_prompt={i.get('n_prompt_tokens')} n_gen={i.get('n_generated')} "
              f"kv_before={i.get('kv_before')} kv_after={i.get('kv_after')} "
              f"fp={str(i.get('fingerprint'))[:16]}")
        print(f"[{name}] after-infer kv_tokens="
              f"{rec['status_after_infer']['kv_tokens']}")
    print(f"[{name}] exit={rc}")
    return rec


# S0: fresh == single cached token (warmup decode) -> literal gate check
run("s0_fresh_single_cached_token")
# S1: 1-token prompt + exactly one decoded token
run("s1_one_token_prompt_one_decode", prompt="The", n_predict=1)
# S2: multi-token prompt + exactly one decoded token
run("s2_multi_token_prompt_one_decode", prompt="The capital of France is",
    n_predict=1)
# S3: cleared memory -> p == -1 -> kv_tokens == 0
run("s3_cleared_kv_zero", clear=True)

# ---- verdict ---------------------------------------------------------------
ok = True
notes = []

s0 = results["scenarios"]["s0_fresh_single_cached_token"]
kv0 = s0["status_fresh"]["kv_tokens"]
if kv0 == 1:
    notes.append(f"S0 fresh: exactly one cached token (warmup decode, p==0) "
                 f"-> kv_tokens == 1  [WL9-22 fix; old code reported 0]")
else:
    ok = False
    notes.append(f"S0 fresh: kv_tokens == {kv0}, expected 1 (single cached "
                 f"token must report 1, not 0)")

for name in ("s1_one_token_prompt_one_decode",
             "s2_multi_token_prompt_one_decode"):
    rec = results["scenarios"][name]
    inf, st = rec.get("infer"), rec.get("status_after_infer")
    if not inf or not inf.get("ok"):
        ok = False
        notes.append(f"{name}: infer not ok: "
                     f"{inf.get('error') if inf else 'no response'}")
        continue
    if inf["n_generated"] != 1:
        ok = False
        notes.append(f"{name}: n_generated != 1 ({inf['n_generated']})")
    expect = inf["n_prompt_tokens"] + inf["n_generated"]
    if st["kv_tokens"] != expect:
        ok = False
        notes.append(f"{name}: kv_tokens {st['kv_tokens']} != "
                     f"n_prompt+n_generated {expect}")
    elif st["kv_tokens"] != inf["kv_after"] + 1:
        ok = False
        notes.append(f"{name}: kv_tokens {st['kv_tokens']} != kv_after+1 "
                     f"{inf['kv_after'] + 1}")
    else:
        notes.append(f"{name}: kv_tokens == n_prompt+n_generated == {expect} "
                     f"(p={inf['kv_after']}; p+1 accounting holds)")

s3 = results["scenarios"]["s3_cleared_kv_zero"]
kv3 = s3.get("status_after_clear", {}).get("kv_tokens")
if kv3 == 0:
    notes.append("S3 after memory.clear: p==-1 -> kv_tokens == 0")
else:
    ok = False
    notes.append(f"S3 after memory.clear: kv_tokens == {kv3}, expected 0")

for name, rec in results["scenarios"].items():
    if rec.get("exit_code") != 0:
        ok = False
        notes.append(f"{name}: driver exit {rec['exit_code']}")

results["invariant_notes"] = notes
results["verdict"] = "PASS" if ok else "FAIL"

out = EV / "gate_result.json"
out.write_text(json.dumps(results, indent=1), encoding="utf-8")
print("\nVERDICT:", results["verdict"])
for n in notes:
    print(" -", n)
print("wrote", out)
sys.exit(0 if ok else 1)
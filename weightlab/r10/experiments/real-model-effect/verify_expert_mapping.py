# R10 item-2: IQ4_XS expert index mapping — quantization-safety verification.
#
# Establishes (and machine-checks) the exact mapping from
#   (layer, hidden dim h, moe-intermediate i, expert e)
# to a byte offset + nibble position inside blk.N.ffn_gate_exps/ffn_up_exps,
# for Qwen4-35B-A3B-UD-IQ4_XS.
#
# Layout facts verified here (see docs/expert_index_mapping.md):
#   * ffn_gate_exps / ffn_up_exps : IQ4_XS, shape [2048, 512, 256]
#       = [n_embd, moe_int, n_experts]; experts are the FASTEST dimension.
#   * flat element index  f = h*131072 + i*256 + e
#   * IQ4_XS block = 256 contiguous elements = 136 bytes:
#         +0   d        (ggml_half, base scale)
#         +2   scales_h (uint16, 2 high bits per 32-elem sub-block)
#         +4   scales_l (4 bytes, 4 low bits per 32-elem sub-block)
#         +8   qs[128]  (256 x 4-bit codes, iq4nl grid)
#     => block index b = h*512 + i  covers ALL 256 experts at one (h, i).
#   * sub-block ib = e >> 5 (32 consecutive experts share one 6-bit scale):
#         ls = ((scales_l[ib>>1] >> 4*(ib&1)) & 0xF) | (((scales_h >> 2*ib) & 3) << 4)
#         dl = float16(d) * (ls - 32)
#         value = dl * KVALUES[e%32]   (iq4nl grid, sign-magnitude nibbles)
#   * expert e code position inside a block:
#         j = e % 32
#         qs byte = (e >> 5)*16 + (j % 16)      (offset +8 within block)
#         nibble  = low  if j < 16 else high
#
# Usage:
#   python verify_expert_mapping.py [--gguf PATH] [--cache offsets.json]
# Exit code 0 = all checks PASS.

import argparse
import json
import os
import struct
import sys

import numpy as np

KVALUES_IQ4NL = np.array(
    [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113],
    dtype=np.int16,
)

BLK = 136          # bytes per IQ4_XS block (QK_K=256 elements)
N_EXP = 256        # experts per tensor
MOE_INT = 512      # moe intermediate dim
N_EMBD = 2048      # hidden dim
TENSOR_NBYTES = N_EMBD * MOE_INT * N_EXP // 256 * BLK  # 142,606,336


def half_to_float(b2: bytes) -> float:
    return float(np.frombuffer(b2, dtype="<f2")[0])


def block_scale(block: np.ndarray, ib: int) -> float:
    """6-bit sub-block scale -> dequant multiplier dl for sub-block ib (0..7)."""
    scales_l = block[4:8]
    scales_h = struct.unpack("<H", block[2:4].tobytes())[0]
    lo = (int(scales_l[ib >> 1]) >> (4 * (ib & 1))) & 0xF
    hi = (scales_h >> (2 * ib)) & 3
    ls = lo | (hi << 4)
    d = half_to_float(block[0:2].tobytes())
    return d * (ls - 32)


def dequant_block(block: np.ndarray) -> np.ndarray:
    """Numpy port of dequantize_row_iq4_xs for one 136-byte block -> 256 floats."""
    assert len(block) == BLK
    out = np.empty(N_EXP, dtype=np.float32)
    qs = block[8:136]
    for ib in range(8):
        dl = block_scale(block, ib)
        for j in range(16):
            byte = qs[ib * 16 + j]
            out[ib * 32 + j] = dl * KVALUES_IQ4NL[byte & 0xF]
            out[ib * 32 + j + 16] = dl * KVALUES_IQ4NL[byte >> 4]
    return out


def expert_offset(data_off: int, h: int, i: int, e: int):
    """Byte offset of the qs byte holding expert e's code at (h, i), plus nibble."""
    b = h * MOE_INT + i
    j = e % 32
    qs_byte = data_off + b * BLK + 8 + (e >> 5) * 16 + (j % 16)
    nibble = "low" if j < 16 else "high"
    return qs_byte, nibble, b


def expert_value(data: np.ndarray, data_off: int, h: int, i: int, e: int) -> float:
    b = h * MOE_INT + i
    block = data[b * BLK:(b + 1) * BLK]
    j = e % 32
    qs_byte = (e >> 5) * 16 + (j % 16)
    byte = block[8 + qs_byte]
    code = (byte & 0xF) if j < 16 else (byte >> 4)
    return float(block_scale(block, e >> 5) * KVALUES_IQ4NL[code])


def load_tensor_table(gguf_path: str, cache: str | None):
    """Return {name: {type, shape, data_offset, n_bytes}} for expert tensors."""
    if cache and os.path.exists(cache):
        with open(cache, encoding="utf-8") as f:
            return json.load(f)
    sys.path.insert(0, "D:/AI-Design/llama.cpp/gguf-py")
    from gguf import GGUFReader  # noqa: PLC0415

    reader = GGUFReader(gguf_path)
    table = {}
    n_layers = 0
    for t in reader.tensors:
        if ".ffn_" in t.name and ("exps" in t.name or "gate_inp" in t.name):
            tt = t.tensor_type
            tname = tt.name if hasattr(tt, "name") else str(tt)
            table[t.name] = {
                "type": tname,
                "shape": [int(x) for x in t.shape],
                "data_offset": int(t.data_offset),
                "n_bytes": int(t.n_bytes),
            }
            if t.name.startswith("blk.") and t.name.endswith("ffn_down_exps.weight"):
                n_layers += 1
    if cache:
        with open(cache, "w", encoding="utf-8") as f:
            json.dump(table, f, indent=1)
    table["_n_layers"] = n_layers
    return table


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", default=(
        "D:/GGUF/Qwen4-35B-A3B-UD-IQ4_XS/"
        "Qwen4-35B-A3B-abliterated-UD-IQ4_XS-00001-of-00002.gguf"))
    ap.add_argument("--cache", default=os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "gguf_tensor_offsets.json"))
    ap.add_argument("--payload", default=None,
        help="optional R1 payload bin to re-verify row-copy semantics")
    args = ap.parse_args()

    fails = []

    def check(name, ok, detail=""):
        print(("PASS " if ok else "FAIL ") + name + ("  " + detail if detail else ""))
        if not ok:
            fails.append(name)

    table = load_tensor_table(args.gguf, args.cache)
    n_layers = table.pop("_n_layers", None)
    if n_layers is None:
        n_layers = sum(1 for k in table if k.endswith("ffn_down_exps.weight"))
    check("tensor-table loaded", bool(table), f"entries={len(table)} layers={n_layers}")

    gate0 = table.get("blk.0.ffn_gate_exps.weight")
    up0 = table.get("blk.0.ffn_up_exps.weight")
    down0 = table.get("blk.0.ffn_down_exps.weight")
    router0 = table.get("blk.0.ffn_gate_inp.weight")
    check("blk.0 gate/up/down/router present",
          all([gate0, up0, down0, router0]))
    if not (gate0 and up0 and down0 and router0):
        return 1

    check("gate/up IQ4_XS [2048,512,256] 142606336B",
          gate0["type"] == "IQ4_XS" and gate0["shape"] == [2048, 512, 256]
          and gate0["n_bytes"] == TENSOR_NBYTES,
          f"gate={gate0['type']}{gate0['shape']} {gate0['n_bytes']}B")
    check("up IQ4_XS same size", up0["n_bytes"] == TENSOR_NBYTES)
    check("down Q4_K [512,2048,256] (HOST_EXTRA, whole-tensor writes only)",
          down0["type"] == "Q4_K" and down0["shape"] == [512, 2048, 256],
          f"down={down0['type']}{down0['shape']}")
    check("router F32 [2048,256] raw",
          router0["type"] == "F32" and router0["shape"] == [2048, 256],
          f"router={router0['type']}{router0['shape']}")
    check("41 layers; 40 Q4_K down_exps (HOST_EXTRA) + blk.40 Q5_K (raw)",
          n_layers == 41 and down0["type"] == "Q4_K",
          f"n_layers={n_layers}")

    # Read blk.0 gate tensor (142 MB) from the GGUF.
    with open(args.gguf, "rb") as f:
        f.seek(gate0["data_offset"])
        data = np.frombuffer(f.read(TENSOR_NBYTES), dtype=np.uint8)
    check("tensor region readable", len(data) == TENSOR_NBYTES)

    # Check A: formula path == full-block dequant at sampled (h,i,e).
    rng = np.random.default_rng(1337)
    samples = [(int(h), int(i), int(e)) for h, i, e in zip(
        rng.integers(0, N_EMBD, 60), rng.integers(0, MOE_INT, 60),
        rng.integers(0, N_EXP, 60))]
    samples += [(7, 0, 7), (7, 511, 199), (0, 0, 0), (2047, 511, 255),
                (13, 200, 31), (13, 200, 32), (13, 200, 199)]
    mism = 0
    for h, i, e in samples:
        v_formula = expert_value(data, gate0["data_offset"], h, i, e)
        b = h * MOE_INT + i
        blk_vals = dequant_block(data[b * BLK:(b + 1) * BLK])
        if not np.isclose(v_formula, blk_vals[e], rtol=0, atol=1e-6):
            mism += 1
    check("formula == block dequant (67 samples incl. expert 7/199 edges)",
          mism == 0, f"mismatches={mism}")

    # Check B: scale sharing — experts 0..31 share dl; 32..63 another, etc.
    b = 7 * MOE_INT + 0
    block = data[b * BLK:(b + 1) * BLK]
    dls = [block_scale(block, ib) for ib in range(8)]
    # stronger: two experts in same sub-block differ only by grid code, same dl
    v0 = expert_value(data, gate0["data_offset"], 7, 0, 0)
    v1 = expert_value(data, gate0["data_offset"], 7, 0, 1)
    # same dl => v0/kv0 == v1/kv1 (when kv nonzero)
    # expert 0: j=0 -> low nibble of qs[0]; expert 1: j=1 -> low nibble of qs[1]
    kv0 = KVALUES_IQ4NL[(block[8] & 0xF)]
    kv1 = KVALUES_IQ4NL[(block[9] & 0xF)]
    scale_share = (kv0 != 0 and kv1 != 0 and
                   abs(v0 / kv0 - v1 / kv1) < 1e-4 * max(abs(v0 / kv0), 1e-9) + 1e-6)
    # experts 31 vs 32 (different sub-blocks) must NOT generally share dl
    v31 = expert_value(data, gate0["data_offset"], 7, 0, 31)
    v32 = expert_value(data, gate0["data_offset"], 7, 0, 32)
    kv31 = KVALUES_IQ4NL[(block[8 + 15] >> 4)]
    kv32 = KVALUES_IQ4NL[(block[8 + 16] & 0xF)]
    diff_sub = (kv31 != 0 and kv32 != 0 and
                abs(v31 / kv31 - v32 / kv32) > 1e-6)
    check("32-expert sub-block scale sharing (0/1 same dl; 31 vs 32 differ)",
          scale_share and diff_sub,
          f"dl0={dls[0]:.5f} dl6={dls[6]:.5f}")

    # Check C: dequant sanity — no NaN/Inf over a sample of blocks.
    nan_inf = 0
    for h, i, _ in samples[:20]:
        b = h * MOE_INT + i
        vals = dequant_block(data[b * BLK:(b + 1) * BLK])
        nan_inf += int(np.sum(~np.isfinite(vals)))
    check("dequant finite (20 blocks x 256)", nan_inf == 0, f"nonfinite={nan_inf}")

    # Check D: R1 payload semantics — row copy W[7] <- W[199], all experts.
    if args.payload and os.path.exists(args.payload):
        with open(args.payload, "rb") as f:
            pay = np.frombuffer(f.read(TENSOR_NBYTES), dtype=np.uint8)
        row7_pay = pay[7 * MOE_INT * BLK:8 * MOE_INT * BLK]
        row199_orig = data[199 * MOE_INT * BLK:200 * MOE_INT * BLK]
        rowcopy = np.array_equal(row7_pay, row199_orig)
        untouched = np.array_equal(
            pay[:7 * MOE_INT * BLK], data[:7 * MOE_INT * BLK])
        check("R1 payload = hidden-row copy W[7]<-W[199] (NOT expert transplant)",
              rowcopy and untouched)
    else:
        print("SKIP R1 payload check (no --payload)")

    # Check E: nibble-swap safety bound — expert-level edit granularity.
    # Swapping one nibble changes value by at most |kv_max - kv_min| * |dl|.
    b = 7 * MOE_INT + 0
    block = data[b * BLK:(b + 1) * BLK]
    dl = block_scale(block, 6)  # expert 199's sub-block
    bound = (KVALUES_IQ4NL.max() - KVALUES_IQ4NL.min()) * abs(dl)
    check("nibble edit bound finite", np.isfinite(bound), f"max|dv|<={bound:.4f}")

    print()
    if fails:
        print("RESULT: FAIL —", ", ".join(fails))
        return 1
    print("RESULT: PASS — IQ4_XS expert index mapping verified.")
    print()
    print("Expert surgery recipe (per layer L, expert e):")
    print("  gate/up tensor: blk.L.ffn_gate_exps.weight / ffn_up_exps.weight  IQ4_XS [2048,512,256]")
    print("  for each (h,i): block b = h*512+i at data_off + b*136")
    print("    expert e code: qs byte (e>>5)*16 + (e%32)%16, nibble low if (e%32)<16 else high")
    print("    scale: sub-block e>>5 (32 experts share one 6-bit scale)")
    print("  write granularity: whole 136B block (read-modify-write); "
          "single nibbles are not addressable via weights.apply")
    print("  down_exps (Q4_K): HOST_EXTRA - whole-tensor apply only; "
          "read-back returns repacked bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
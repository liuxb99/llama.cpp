# R10 Item-2: IQ4_XS Expert Index Mapping — Verified Reference

Status: **VERIFIED** (`verify_expert_mapping.py`, 12/12 PASS, exit 0)
Model: `D:/GGUF/Qwen4-35B-A3B-UD-IQ4_XS/Qwen4-35B-A3B-abliterated-UD-IQ4_XS-00001-of-00002.gguf`
(shard 1 of 2; SHA256 `ba74a00bd2cecd3c64af682668fc7d28175765f769c020b8026a37d998c0b50e`)
Driver: `D:/AI-llama-cpp/llama-wl-r10-driver` (build SHA `9549e74…fa8bd7c5d`)
Date: 2026-12-22

---

## 1. Model structure facts (verified against GGUF header)

- **41 layers**: `blk.0` … `blk.40`.
- Per layer, MoE tensors:
  | tensor | type | shape | bytes | buffer class |
  |---|---|---|---|---|
  | `ffn_gate_inp.weight` (router) | F32 | [2048, 256] | 2 MB | raw |
  | `ffn_gate_exps.weight` | **IQ4_XS** | [2048, 512, 256] | 142,606,336 | raw |
  | `ffn_up_exps.weight` | **IQ4_XS** | [2048, 512, 256] | 142,606,336 | raw |
  | `ffn_down_exps.weight` | Q4_K (blk.0–39) / **Q5_K (blk.40)** | [512, 2048, 256] | 184,549,376 (Q4_K) | **HOST_EXTRA** (Q4_K only) / raw (Q5_K) |
  | `ffn_gate_inp_shexp.weight` | — | — | — | raw |
- **256 experts**, moe intermediate 512, hidden 2048.
- HOST_EXTRA census from G-A1-3 gate evidence
  (`weightlab/r10/evidence-l1/G-A1-3/gate_result.json` @ driver tree):
  `host_extra_hist = {"q4_K": 40}` — exactly the 40 `ffn_down_exps` of blk.0–39.
  `blk.40.ffn_down_exps` (Q5_K), `token_embd` (Q5_K), `output` (Q6_K) are **not** repacked.

## 2. IQ4_XS block anatomy (136 bytes = 256 elements)

From `ggml/src/ggml-common.h` (`struct block_iq4_xs`) and `ggml-quants.c`
(`dequantize_row_iq4_xs`), cross-checked numerically in §4:

```
byte  0..1    d         ggml_half, base scale
byte  2..3    scales_h  uint16: 2 high bits per 32-element sub-block (8 sub-blocks)
byte  4..7    scales_l  uint32: 4 low bits  per 32-element sub-block
byte  8..135  qs[128]   256 x 4-bit codes on the iq4nl grid
```

Dequantization of element `e` (0..255) inside one block:

```
ib = e >> 5                      # sub-block 0..7 (32 consecutive experts)
ls = ((scales_l[ib>>1] >> 4*(ib&1)) & 0xF) | (((scales_h >> 2*ib) & 3) << 4)
dl = float16(d) * (ls - 32)
j  = e & 31                      # position in sub-block
qs_byte = (e >> 5)*16 + (j % 16)          # offset within qs[]
code    = low nibble if j < 16 else high nibble of qs[qs_byte]
value   = dl * KVALUES_IQ4NL[code]
# KVALUES_IQ4NL = [-127,-104,-83,-65,-49,-35,-22,-10, 1,13,25,38,53,69,89,113]
```

**Key consequence:** a tensor of shape [2048, 512, 256] has flat element index
`f = h*131072 + i*256 + e` — **experts are the fastest-varying dimension**.
One 136-byte block `b = h*512 + i` therefore contains data for **all 256
experts** at one (hidden-dim, moe-intermediate) position.

## 3. Expert index mapping (the surgery coordinate system)

For layer `L`, expert `e`, position `(h, i)` in `blk.L.ffn_gate_exps.weight`:

```
block index      b   = h*512 + i
block byte addr     = data_offset(L, gate) + b*136
expert code byte    = block + 8 + (e>>5)*16 + (e%32)%16
nibble             = low  if (e%32) < 16  else high
scale group        = e >> 5   (32 experts share one 6-bit scale)
```

`verify_expert_mapping.py::expert_offset()` implements exactly this;
`gguf_tensor_offsets.json` (committed cache) holds every expert tensor's
`data_offset`/`n_bytes` so offsets need no GGUF re-parse.

Worked example (expert 7 vs expert 199, both at (h=7, i=0)):
- expert 7:  `ib=0`, qs byte 7,  **low** nibble
- expert 199: `ib=6`, qs byte `6*16+7 = 103`, **low** nibble
- same sub-block position, different qs bytes and different scale groups.

## 4. Quantization-safety verification (what was checked)

`verify_expert_mapping.py` — all 12 checks PASS:

1. tensor table loads; blk.0 gate/up/down/router present with expected types/shapes
2. gate/up = IQ4_XS [2048,512,256], 142,606,336 B; up identical size
3. down = Q4_K [512,2048,256] (HOST_EXTRA); blk.40 down = Q5_K
4. router = F32 [2048,256]
5. 41 layers confirmed (40 Q4_K + 1 Q5_K down_exps)
6. **formula == full-block dequant** at 67 sampled (h,i,e) incl. expert 7/199
   edges, 0 mismatches (numpy port of `dequantize_row_iq4_xs`)
7. **32-expert scale sharing**: experts 0/1 (same sub-block) share `dl`;
   experts 31/32 (adjacent sub-blocks) differ
8. dequant finite (no NaN/Inf) over 20 blocks × 256 values
9. **R1 payload re-verified**: `payloads/e199_to_e7_L0.bin` row h=7 is
   byte-identical to original row h=199; all other rows untouched
10. nibble-edit value bound finite (max |Δv| ≤ 240·|dl| per nibble flip)

Re-run: `python verify_expert_mapping.py --payload payloads/e199_to_e7_L0.bin`
(exit 0 = all pass; ~45 s first run builds the offset cache, then <1 s).

## 5. R1 relabeling (important correction)

R1's payload `e199_to_e7_L0.bin` was **originally described as an
"expert transplant" (e199 → e7)**. Byte-level verification proves it is a
**hidden-row copy**: `W[7, :, :] ← W[199, :, :]` — one hidden-dim row
(512 blocks × 136 B) replaced wholesale, which touches **all 256 experts
simultaneously** (every block spans all experts). It is *not* expert-level.
The R1 negative effect result stands as a **row-copy perturbation** result;
the label is corrected here and in downstream reports. (User directive:
「不可把 embedding row 修改誤稱為 expert transplant」— confirmed and applied.)

## 6. True expert-level surgery recipe (for the E-family experiments)

Target tensors: `blk.L.ffn_gate_exps.weight` / `ffn_up_exps.weight` (IQ4_XS, raw).

1. `weights.read` the full tensor (or rely on COW after first write).
2. For each block `b` to edit: read-modify-write the **whole 136-byte block**:
   - decode all 256 expert values at that (h,i) (formula in §2);
   - apply the intended change to expert `e`'s value(s);
   - re-encode: pick codes on the iq4nl grid, keep the sub-block scale unless
     intentionally rescaling (a scale change affects **all 32 experts** in
     sub-block `e>>5`);
   - `weights.apply` the 136-byte block.
3. **Driver write rules** (`tools/wl-driver/wl_driver.cpp`, verified):
   - partial writes to quantized tensors must be **block-aligned**
     (`mem_offset % 136 == 0` and `size % 136 == 0`, else `quant_block_misaligned`)
     → a single nibble is not addressable; granularity = one 136 B block;
   - HOST_EXTRA tensors (the 40 Q4_K `ffn_down_exps`) accept **whole-tensor
     writes only**; partial writes are refused (`buffer_class_extra`);
   - first write swaps the tensor buffer to a private COW copy; the kernel
     reads the same `->data` (moe_cache_size = 0), so edits are visible
     without reload; `memory.clear`/rollback restores from the immutable file.
4. Safety invariants per experiment: original GGUF untouched (read-only mount),
   no NaN/Inf in dequant sample, cross-process reproducible fingerprint,
   rollback verified.

## 7. Open items

- **O1 — down_exps write visibility**: whole-tensor `apply_full` on a HOST_EXTRA
  tensor was proven *accepted* (G-A1-3 Control A, original bytes) but not yet
  proven *kernel-visible* with edited bytes (the repack buffer is write-only by
  design). Proposed cheap test: apply_full one Q4_K down_exps with a known
  small perturbation → fingerprint must change; if not, down_exps edits are
  inert and all expert surgery must go through gate/up (IQ4_XS).
- **O2 — E-family experiments**: expert-level gate/up block surgery on the dev
  set using §6, one variable group per experiment, dev→test two-stage.
- G-A1-1 determinism failure and G-A6-2 fingerprint-invariance root causes
  remain open (item 3 of the R10 task).

## 8. Files

- `verify_expert_mapping.py` — verification script (this document's §4)
- `gguf_tensor_offsets.json` — cached tensor offsets/shapes/types (205 entries)
- `payloads/e199_to_e7_L0.bin` — R1 payload (row-copy evidence)
- Evidence: driver tree `weightlab/r10/evidence-l1/G-A1-3/gate_result.json`
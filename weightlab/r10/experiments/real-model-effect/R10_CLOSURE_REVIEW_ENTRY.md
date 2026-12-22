# WeightLab R10 結案審查入口（Claude 獨立審查準備）

**狀態：R10 CLOSED** — 2026-12-23（台北）結案批准。本文件為 Claude 審查的唯一入口；所有細節向後引用既有證據檔，不重跑任何已 PASS 實驗。

---

## 1. 三路分支與 SHA（審查入口）

| 分支 | 倉庫 | 基底 | HEAD | 內容 |
|---|---|---|---|---|
| `weightlab/r10-driver` | github.com/liuxb99/llama.cpp（fork） | `3b527392a`（ggml-org/llama.cpp upstream） | **`97431bd8a`** | wl-driver 本體 + drvfuzz + L1/L2 gates + MTP fingerprint patch（`f46423db6`）+ G-A1-1 PASS 證據（`e263a6e16`）+ G-R-2 PASS 證據（`97431bd8a`） |
| `weightlab/r10-real-effect` | github.com/liuxb99/llama.cpp（fork） | `3b527392a` | **本結案 commit**（見 git log；前值 `9d9d71af4`） | 40 題矩陣、gate 腳本（`b50608c99` caps 公式修正）、REPORT_CLAUDE_REVIEW.md、本結案文件 + `results/r10_closure_evidence/`（scratch 證據入庫） |
| `weightlab/r10-numerics` | github.com/liuxb99/MoE-Streaming-Slice-Runtime（origin） | `d780ed260`（main） | **`b068244`** | R9→R10 numerics 全鏈、l4gates 測試、G-A6-2 證據（`5fd27ed`、`b068244`）、probe12_test.go（PROBE_C）、tmp_ggufdump |

Worktree（本機，R11 沿用）：
- driver：`D:/AI-llama-cpp/llama-wl-r10-driver`（clean，HEAD `97431bd8a`）
- effect：`D:/AI-llama-cpp/llama-wl-r10-effect`
- m3：`D:/AI-llama-cpp/wsl-r10-m3`（clean，HEAD `b068244`）

唯讀模型：`D:/GGUF/Qwen4-35B-A3B-UD-IQ4_XS/`（2 shards；shard1 SHA256 `ba74a00bd2cecd3c64af682668fc7d28175765f769c020b8026a37d998c0b50e`，實驗後驗證未變）。
O87 = R11 真實 GGUF 實驗平台；R10 已完成項目不得重跑。

---

## 2. Gate 最終狀態（全部有證據檔，不重跑）

| Gate | 結果 | 證據位置 |
|---|---|---|
| G-R-2 可重現建置 | **PASS** — 兩連次 clean build（中間 rmdir），build_hash1==build_hash2=`2f638278`；caps_accuracy **122/122 exact**（gate 腳本公式修正 `b50608c99` 之後） | driver worktree `weightlab/r10/evidence-l1/G-R-2/gate_result.json`（`97431bd8a`）；原始輸出 `results/r10_closure_evidence/gate_r2_rerun3b.out` |
| G-A1-1 drvfuzz | **PASS** — 4 legs（toy+real × cpu-safe/extra-whole）各 10001 ops，0 violations，0 crashes；run8 0xC0000409 歸因記憶體壓力（directive item 4） | driver `weightlab/r10/evidence-l1/G-A1-1/`（`e263a6e16`） |
| G-A6-2 因果可觀測性 | **102/114** 載入張量 fingerprint 可見；12 張量位元組層面存活但函數性吸收（§3） | m3 `weightlab/r10/evidence-l4/G-A6-2/raw/per_tensor.jsonl` + `verdict.json`；A/B 證據 `results/r10_closure_evidence/ga62_ab/` |
| G-A6-3 / G-A7 / G-A4 / G-A5 / G-BASE / G-X-1 | PASS（R9 遺留鏈，見 m3 log） | m3 各 evidence 目錄 |

**Driver exe SHA256**：新（post-MTP patch）`5e5ab1e3…aec3a`；舊版保留為 `build-r10/bin/wl-driver_old.exe`（A/B 對照用）。

---

## 3. 核心實驗條件整理（審查重點）

### 3.1 114/126 → 更正為 102/114（三層級：僅 byte/behavior 層）

**計數來源（raw per_tensor.jsonl run5，2026-12-22 12:22 UTC）**：fixture 共 122 張量 = **114 載入（apply→infer→clear 循環）+ 8 file-only（仅指紋比對）**。114 個載入張量中 **102 個 changed_prompts=true，12 個 unchanged**。Report 舊文「114/126」為 applied(114)+unchanged(12) -double-count 錯誤，已於本結案更正（report §5d 同步修正）。

**實驗條件**：每張量 k=1 全張量 FSR edit → 8 prompts 推論指紋比對 → clear → restore。pre-patch unchanged=30；MTP driver patch（`f46423db6`，MTP block decode 折入推論指紋）後 unchanged=12，**18 個 blk.4 張量轉為可見**。A/B 隔離（`ga62_ab/ab_old_driver.json`、`multi_tensor_results.json`）：Go router-parity patch 貢獻 = 0；全部改善來自 driver patch。

### 3.2 12 個功能吸收案例（PROBE12 普查條件）

**方法（probe12_test.go，PROBE_C=1/64 relative-delta probe）**：對每個 unchanged 張量，64 prompts，量測 {bytes, nan, inf, maxAbs, meanAbs, absDeadZone, relBytesDiffer, decision flips}。原始輸出：`results/r10_closure_evidence/probe12_c05.out` + `probe12_census.json`。

| 張量 | 結果 | 機制 |
|---|---|---|
| blk.0–3 `ffn_gate_inp`（4 個 router） | 位元組全改（absDeadZone=0），proportional delta 下 **decision 8/64 翻轉**；gate 的 uniform parity delta 下 0 翻轉 | top-k **tie-edge** 存活但刀鋒：等比例擾動可翻轉排序，gate 的符號翻轉模式恰好維持 top-k 排序 |
| blk.4 router + shexp gate（2 個） | 位元組全改，0 翻轉 | 飽和路徑 |
| attn_k / attn_q_norm / attn_k_norm（3 個） | 位元組全改，0 翻轉 | 僅供飽和 softmax 路徑 |
| hc_ffn_up / hc_ffn_down_inject（2 個） | 位元組全改，0 翻轉 | 分支門控吸收 |
| nextn.hnorm（1 個） | 位元組全改，0 翻轉 | 架構性不敏感（同族 hc_head_up/enorm/hc_head_norm 皆可見 → 非 driver 缺陷） |

**FP 極值吸收假說已 REFUTED**：12 張量全部 nan=0/inf=0/absDeadZone=0，maxAbs 0.119–0.625（幅度溫和）。吸收是函數性的（top-k/softmax 飽和），非數值極端。

### 3.3 18 個 MTP-visible 張量（全部 blk.4.*，raw 差集驗證）

MTP patch 前不可見、patch 後指紋改變的 18 張量（per_tensor.jsonl run4→run5 unchanged 集合差集，2026-12-23 重新解析驗證）：

```
blk.4.attn_output.weight      blk.4.attn_q.weight           blk.4.attn_v.weight
blk.4.ffn_down_exps.weight    blk.4.ffn_down_shexp.weight   blk.4.ffn_gate_exps.weight
blk.4.ffn_gate_shexp.weight   blk.4.ffn_up_exps.weight      blk.4.ffn_up_shexp.weight
blk.4.hc_attn_down_inject.weight                  blk.4.hc_attn_norm.weight
blk.4.hc_attn_up.weight       blk.4.hc_ffn_norm.weight      blk.4.nextn.eh_proj.weight
blk.4.nextn.enorm.weight      blk.4.nextn.hc_head_down.weight
blk.4.nextn.hc_head_norm.weight                   blk.4.nextn.hc_head_up.weight
```

A/B 細節：`ga62_ab/multi_tensor_results.json`（3/4 測試 nextn 張量可見）；`ga62_ab/ab_old_driver.json`（舊 driver 對照：指紋不變）。nextn.hnorm 架構性不敏感為合法發現（非 driver 缺陷）。

### 3.4 Router 8/64 翻轉的實驗條件

- 物件：blk.0–3 `blk.N.ffn_gate_inp.weight`（F32，64 experts，top-k=4 選拔）。
- 擾動：proportional per-element delta，relC=1/64（PROBE_C 環境變數可調）。
- 判定：每 prompt 記錄選中 expert 集合是否改變；64 prompts 中 8 個發生翻轉（12.5%）。
- 對照：gate G-A6-2 的 uniform expert-parity sign delta（符號翻轉模式）→ 0/64 翻轉。兩種擾動模式的差異本身即結論：**router 對「保持排序」的擾動免疫，對「打亂排序」的擾動在 tie-edge 上敏感**。

---

## 4. 三層級區分（不得混為一談）

| 層級 | 定義 | R10 實證 |
|---|---|---|
| **L1 位元組層** | edit 改變了權重位元組（caps/readback sha、byte census） | 122/122 caps exact（G-R-2）；12 吸收張量 absDeadZone=0（位元組全改） |
| **L2 行為層** | 推論輸出改變（指紋/token/decision flip） | 102/114 載入張量指紋可見；12 張量 L1 PASS 但 L2 unchanged = 函數性吸收（回報機制類別，非 edit 失敗） |
| **L3 能力層** | 凍結驗證器分數相對 baseline 改善 | **40 題矩陣 FAIL**：無任何變體打敗 frozen baseline 28/40（best 27/40, net=−1；router a=0.5: 24/40 net=−4；a=0.25: 22/40 net=−6）；held-out 13/20 |

**R10 總結論**：L1 全綠、L2 大面積綠（102/114）、L3 未達成。L2 unchanged ≠ edit 失敗；L2 changed ≠ 能力改善。R10 证明的是「可審計、可回滾、可觀測的權重手术管線」，尚未證明「能力改善」。

---

## 5. 證據保存清單（全部入庫，C: 99% 滿亦不刪）

- `results/r10_closure_evidence/`（本 commit 新增）：probe12_census.json、probe12_c05.out、toy_gr2_truth.json（Go dumper ground truth，122 張量，caps 公式驗證 0 mismatches）、gate_r2_rerun3b.out、ga62_ab/（final_restore.json = F0==final 回滾證據、ab_old_driver.json 舊 driver 對照、multi_tensor_results.json、result_new.json、*.bin orig/edit 位元組、blobs.meta）+ PROVENANCE.md。
- m3：`weightlab/r10/evidence-l4/G-A6-2/raw/`（per_tensor.jsonl 7 runs、verdict.json、file_only.jsonl、baseline_fingerprints.jsonl）。
- driver：`weightlab/r10/evidence-l1/G-R-2/`、`G-A1-1/`（gate_result.json + 原始記錄）。
- effect：REPORT_CLAUDE_REVIEW.md（§5c–5e 含本結案更正）、results/ 全部矩陣輸出。
- 回滾證據：`ga62_ab/final_restore.json`（restored=true）；driver exe 舊版 `wl-driver_old.exe` 保留。
- `ga62_ab/` 的 8 個 *.bin edit-payload 依 repo gitignore 政策（*.bin，source+docs only）保留於磁碟不入庫；位元組身分由 `blobs.meta`（hnorm A/B 對之 orig/edited sha256）與 `result_new.json` 保存，且可由唯讀模型+編輯規格重現。
- 模型 shard1 SHA256 實驗前後驗證未變（`ba74a00b…`）。

---

## 6. Claude R11 審查問題

**Q1（關鍵權重定位）**：R10 已證明 L1/L2 管線可用且 12 個張量函數性吸收、40 題矩陣 L3 FAIL。在 Qwen4-35B-A3B（35B-A3B MoE，64 experts，top-k）上，如何系統性地找到「真正影響推論能力」的關鍵權重？候選方向：(a) 以 decision-flip 靈敏度（3.4 的 tie-edge 探測）掃描全層 router 而非只 blk.0–4；(b) 以梯度/積分（layer-wise ablation）取代盲測 FSR；(c) 以 held-out 20 題的錯題分佈反推能力缺口对应權重群。請裁決方向與否決理由。

**Q2（最小可重現改善）**：如何用最小修改取得可重現的能力改善？R10 矩陣顯示單張量/單群組全張量 FSR（a=0.25–1.0）best net=−1。候選方向：(a) 更小的修改幅度（a≤0.1）+ 更多 seed 取平均_noise floor；(b) 結構性最小修改（如只改 router tie-break 策略而非權重值）；(c) 多張量組合（矩陣 best 為混合變體）。請裁決。

**Q3（gate 判準提案之採納）**：report §5d 提議 R11 gate 判準改为「L1 bytes-changed AND L2 behavior-changed OR 明確吸收類別」；本結案 §4 三層級表為其正式化。是否採納為 R10→R11 交接標準？

**Q4（12 吸收張量之處理）**：blk.0–3 router 在 tie-edge 條件下 8/64 翻轉——是否值得在 R11 將 router 擾動從 parity-sign 改為 tie-breaking-aware 模式再測 L2？還是接受「tie-edge 存活」為最終分類？

---

## 7. R11 平台與紀律

- O87 保留作為 R11 真實 GGUF 實驗平台；R10 已 PASS 項目（G-R-2、G-A1-1、G-A6-2 量測、PROBE12 普查）**不得重跑**。
- 不新增重複工具：probe12_test.go（PROBE_C）、tmp_ggufdump、gate_r2.py、run_gate_r2.py wrapper 均沿用。
- 既有已知陷阱（PATH shadowing `_tool_env()`、cc1plus -1073741790、git-bundle DLL、MemoryError streaming hash、per_tensor.jsonl schema）已固化於 weightlab-gguf-research skill。

*結案批准：使用者 2026-12-23 directive（8 項要求全部落实）。等待 Claude 裁決 R11 方向。*
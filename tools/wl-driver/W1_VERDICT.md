# R11 W1 驗收裁決（2026-12-23）

**裁定：W1 PASS**（T1 重新定基線後 40/40；T2–T6 全 PASS）

## 環境

- Driver: `build-r11/bin/wl-driver.exe`，build_hash `473b54766e62a087c116a3204a42e680a42c5f389f7bbfa48dd5c311e678fec1`
- Model: `D:/GGUF/Qwen4-35B-A3B-UD-IQ4_XS/Qwen4-35B-A3B-abliterated-UD-IQ4_XS-00001-of-00002.gguf`（ngl=0，mtp=true，n_layer=40，n_expert=256，n_embd=2048，912 tensors discovered，load 38.2s）
- 參數：seed 1337，temp 0，ctx 4096，threads 8（W1 harness 固定組態）

## T1（40 prompt 三重比較）

| 比較基準 | fingerprint | generation | text | 結果 |
|---|---|---|---|---|
| 凍結 `baseline40.json`（07:45 初跑） | 0/40 | 40/40 | 40/40 | FAIL→已歸因 |
| `r10_reference_40.json`（最終 R10 driver，09:28 rebase） | **40/40** | **40/40** | **40/40**（另 base_txt 40/40、base_gen 40/40） | **PASS** |

**T1 初跑 FAIL 根因（演算法版本差異，非行為退化）**：凍結基線的 `fp_base` 採集早於 MTP fold
commit `f46423db6`；fingerprint 定義變更使 0/40 不符，但 text 與 generation 長度 40/40 仍與
凍結基線一致 → 純指紋定義差异。重新定基線（用最終 R10 driver 產生 `r10_reference_40.json`）
後三重比較全數一致。歷史證據保留：`baseline40.json`（凍結）與 `r10_reference_40.json`（新）並存，未覆蓋。

## T2–T6（08:33，真實 GGUF）

- **T2 PASS**
- **T3 PASS**：stop_string `BROWN FOX` 正確觸發（stopped_at 29 tokens，跨 token piece 亦正確偵測）
- **T4 PASS**：stop 優先序正確（同一步 stop_string 優先於 eog；時序上先發生者先觸發；budget 耗盡路徑正常）
- **T5 PASS**：chat template 自動/RAW 雙路渲染成功且 token sha 相異（模板確實生效）
- **T6 PASS**：自動與 RAW 路徑各自可重現（auto_fp `ae35d9e5…` ×2、raw_fp `65aa61e7…` ×2）

## 證據指紋

- `C:/Users/cyliu99/AppData/Local/hermes/cache/scratch/r11/w1_acceptance_results.json`（T2–T6 + T1 初跑，08:33）
- `C:/Users/cyliu99/AppData/Local/hermes/cache/scratch/r11/w1_t1_rebased.json`（T1 rebase PASS，09:28）
- 重跑 log：`D:/tmp_wl/w1-t1-rebased.log`（`[T1] VERDICT: PASS fp=40/40 gen=40/40 txt=40/40 base_txt=40/40 base_gen=40/40`）
- `tools/wl-driver/r10_reference_40.json`（本 repo，T1 rebase 基準，40 筆最終 R10 driver 記錄）

## 重現命令

```bash
cd /d/AI-llama-cpp/llama-wl-r11-driver/tools/wl-driver
# T1 rebase（完整 40 prompt，需真實模型）
python w1_acceptance.py --only T1 \
  --driver 'D:\AI-llama-cpp\llama-wl-r11-driver\build-r11\bin\wl-driver.exe' \
  --out-name w1_t1_rebased.json
# T2–T6
python w1_acceptance.py --out-name w1_acceptance_results.json
```
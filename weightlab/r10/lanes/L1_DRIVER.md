# L1 — driver 核心（Muse-1 / Agent 1）

分支：fork `weightlab/r10-driver`（worktree `D:/AI-llama-cpp/llama-wl-r10-driver`，基點 `3b527392a`）。
環境：ODA（建置與實測）、MAC、AND（現不可達 → 對應腿 NOT_VERIFIED_REMOTE）。

## 目標閘門
G-A1-1～7、G-A3-5、G-R-2、G-X-5（全文見 `03_ACCEPTANCE_GATES.md` 與 `contracts/r10-acceptance-gates.json`）。

##  defects（02）
WL9-01、WL9-05、WL9-07、WL9-16、WL9-18、WL9-21、WL9-22。

## 要改的檔案
llama.cpp fork 內 wl-driver 相關原始碼（grep `wl-driver` CMakeLists 定位；R9 基線已含）。Go 端 enginedriver 協定 v2 用戶端屬 L5（Agent 2），本路只交付協定 v2 文件＋driver 實作。

## 交付
BufferClass（HOST_FILE/HOST_EXTRA/DEVICE）、caps profile＋moe_cache、探索 v2（name+shape+type+nbytes+role）、私有副本回收、apply_full 守門、協定 v2、三平台建置腳本（ODA CPU/CUDA、MAC、AND）、`drvfuzz`、記憶體自報（G-A3-5）。

## 指令（建置/測試/證據）
- CPU：`cmake -B build-r10 -G Ninja -DCMAKE_BUILD_TYPE=Release`（旗標對齊 `llama-wl-r9-b/build-r9b-cuda/CMakeCache.txt` 慣例；TESTS=OFF）。
- CUDA：`cmake -B build-r10-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON ...`（背景先行，完整建置 ~20–40 分鐘）。
- 測試：`ctest`／driver 自帶測試＋Go 端 enginedriver（跨 repo 協調由 Hermes）。
- 證據包：`weightlab/r10/evidence-l1/<gate-id>/evidence_bundle.json` + `required_tests.txt` + 原始紀錄（>1MB → `D:/AI-llama-cpp/r10-evidence-raw/l1/`）。

## 預期輸出
每個 G-A1-* 閘門：真實模型（唯讀 `D:/GGUF/Qwen4-35B-A3B-UD-IQ4_XS/`）或 R9 toy 上之實際執行紀錄＋有限值／一致性判準通過；G-R-2：連續兩次乾淨建置 build_hash 相同；G-X-5：三平台腳本存在且 ODA 腿實跑，MAC/AND 腿腳本＋NOT_VERIFIED_REMOTE 記錄。

## 失敗回滾
`one code rollback`（ONE --expect-sha 流程）；或 `git checkout -- <file>`；必要時 `git reset --hard` 回上一個已推送 commit（push 前不改寫已推送歷史）。

---
*Copied verbatim from orchestrator card `D:/AI-llama-cpp/wsl-r10/weightlab/r10/lanes/L1_DRIVER.md` (2026-12-21) as the first commit of lane L1. Scope updates (if any) are recorded on this branch copy.*
# PROC SAFETY — 程序安全管理（最高優先級永久工程規則）

生效：2026-12-24。強制執行方式：共用模組 `tools/proc_safety/proc_safety.py` +
獨立回歸測試 `tools/proc_safety/test_proc_safety.py`（不是只靠提示詞）。
執行期副本：`%LOCALAPPDATA%\hermes\scripts\proc_safety.py`（供巡檢/清理腳本匯入）。
帳本：`%LOCALAPPDATA%\hermes\proc_ledger\ledger.json`（mkdir-lock 保護）。

## 十一條規則（原文編號）

1. **永久保護名單**：Hermes、Hermes Gateway、ChatGPT、RDC（RustDesk/mstsc）、
   Tailscale 及其必要服務，禁止終止。
2. **禁止按名稱批量殺**：禁 `taskkill /IM`、`Stop-Process -Name`、無差別強制清理。
3. **受管程序帳本**：每筆記錄 PID、建立時間、完整執行檔路徑、父程序、任務 ID、
   租約（擁有者+狀態+到期）、工作狀態。
4. **只清理本任務程序**：須同時滿足「本任務明確建立 + 已無工作（idle/done）+
   身分一致（PID+建立時間+exe 路徑三驗）」，防止 PID 重用誤殺。
5. **活動保護**：所有正在驗收、推理、編譯、下載及其他代理使用的程序
   （lease_state=running 或租約未到期）一律受保護。
6. **Dry-run 先行**：清理前列出目標與理由；無法確認歸屬 → 跳過不清理。
7. **優先正常退出**：`taskkill /PID`（不加 /F）；逾時未退出 → 記錄
   `kept-after-timeout` 並保留，不升級為強制終止。
8. **根因追查**：見下節；所有巡檢/清理/重啟/驗收腳本已審計修復。
9. **獨立回歸測試**：覆蓋自身保護、父子程序、同名程序、PID 重用、並行任務、
   活動租約、dry-run 門控、graceful-timeout 保留（8 組 25 項檢查）。
10. **寫入指引與 Git**：本文件 + 模組入 Git；Hermes 永久記憶與技能同步。
11. **誤殺證據保留**：誤殺造成的驗收失敗保留原始證據，修復後重新驗收，
    不得直接改判 PASS。

## 根因追查（規則 8）——歷次誤殺

### 事故 A：2026-12-24 W2 run2 T8 假失敗（誤殺 w1 driver）
- 現象：run2 T8 報 `rc=1`，看似 W1 回歸失敗。
- 根因：為清 run2 殘留進程，對舊 tasklist 讀到的 PID 直接
  `taskkill /PID 100756 /F` —— 該 PID 是 run2 T8 的 w1 driver，
  正被 w1_acceptance 使用中；**無身分再驗證、無租約檢查**。
  另 `taskkill /PID 97360 /T /F` 的 /T 樹殺未檢查子程序工作狀態。
- 證據保留（規則 11）：`D:/tmp_probe3/w2_full_run2/`（JSON+log 原樣保留，
  未改判）；重新驗收 = run3 的 T8（進行中），以 run3 結果為準。

### 事故 B：名稱批量殺的系統性風險（歷史 Hermes 誤殺根因）
- 本機 gateway、browser daemon、kernel runner **全部是 python.exe**。
  任何 `taskkill /IM python.exe /F` 或 `Stop-Process -Name python`
  會一口氣殺掉 Hermes 自身 —— 這是最高的历史誤殺根因。
- 修復：規則 2 禁用名稱批量殺；清理只走帳本 + PID + 三驗。

### 事故 C：PID 重用誤判
- Windows PID 會回收。記錄的 PID 在清理時可能已被無關進程重用。
- 修復：`verify()` 比對 PID + 建立時間 + exe 路徑；不合 → `skip:pid-reuse`。

### 事故 D（測試兩輪发现，已修）：保護名單誤匹配解譯器自身路徑
- 第一輪（7/25 FAIL）：初版 `is_protected` 以 "hermes" 匹配 **exe 路徑** →
  Hermes 解譯器位於 `...\hermes\tools\python-3.14.9\...`，所有 python 進程被誤保護。
- 第二輪（同 7 項 FAIL）：改為只匹配 cmdline 後仍失敗 —— **CIM CommandLine 的
  argv[0] 就是完整 exe 路徑**，"hermes" 依然命中。
- 最終修復：比對前先將 exe 路徑從 cmdline haystack 中剝除；保護名單按「角色」
  匹配 —— 服務看剩餘 cmdline（hermes_cli/gateway/browser_harness/kernel_runner），
  應用程式看 exe/name（ChatGPT/RustDesk/mstsc/Tailscale）。
- 教訓：**解譯器安裝路徑 ≠ 程序角色；argv[0] 會重複 exe 路徑，比對前必須剝除。**

## 模組 API（proc_safety.py）

- `register(pid, task_id, lease_owner, state, lease_seconds, notes)` — 入帳本。
- `launch(cmd, task_id, ...)` — 唯一核准的啟動路徑（啟動即入帳本）。
- `plan_cleanup(task_id)` — dry-run 計劃：每個目標/跳過附理由。
- `cleanup(task_id, dry_run=True, graceful_timeout=15)` — 規則 6+7 執行。
- `set_state(pid, state)` — 工作狀態轉換（running→idle→done）。
- `audit()` — 帳本健康檢視：開放列、stale 列、未入帳活進程。
- CLI：`python proc_safety.py audit | ledger | cleanup <task> [--execute]`

## 驗收腳本整合規定

- 驗收/推理/編譯/下載進程一律 `launch()` 或 `register()` 入帳本，
  state=running；完成後 `set_state(idle|done)`。
- 清理一律 `cleanup(task_id)` 先 dry-run 後 execute；禁用 /IM 與 /F。
- 跨任務清理：只清自己 task_id 的列；其他任務的列唯讀。
"""Watch for MATRIX_DONE, then rerun G-A1-1 gate with the fixed drvfuzz.

R10 item-3: G-A1-1 deterministic bad_alloc fix (raw-span build_wlx + bad_alloc
guard) must be re-verified on the full 4-leg battery. Waits for the effect
matrix runner to release the real-model driver first (32 GB RAM machine).
"""
import subprocess, sys, time
from pathlib import Path

MATRIX_OUT = Path("D:/AI-llama-cpp/llama-wl-r10-effect/weightlab/r10/experiments/real-model-effect/matrix_run.out")
GATE_DIR = Path("D:/AI-llama-cpp/llama-wl-r10-effect/weightlab/r10/scripts/gates")
LOG = Path("D:/AI-llama-cpp/llama-wl-r10-effect/weightlab/r10/experiments/real-model-effect/gate_a1_1_rerun.out")
MAX_WAIT_S = 3 * 3600
POLL_S = 60

def matrix_done():
    try:
        return "MATRIX_DONE" in MATRIX_OUT.read_text(encoding="utf-8", errors="replace")
    except FileNotFoundError:
        return False

t0 = time.time()
print(f"[watcher] waiting for MATRIX_DONE (max {MAX_WAIT_S}s)", flush=True)
while not matrix_done():
    if time.time() - t0 > MAX_WAIT_S:
        print("[watcher] TIMEOUT waiting for matrix; starting gate anyway", flush=True)
        break
    time.sleep(POLL_S)
print(f"[watcher] matrix done after {time.time()-t0:.0f}s; starting G-A1-1 rerun", flush=True)

with open(LOG, "w", encoding="utf-8") as f:
    p = subprocess.run([sys.executable, "gate_a1_1.py"], cwd=str(GATE_DIR),
                       stdout=f, stderr=subprocess.STDOUT)
print(f"[watcher] gate_a1_1 exit={p.returncode} log={LOG}", flush=True)
# print last lines of the gate log for the record
tail = LOG.read_text(encoding="utf-8", errors="replace").splitlines()[-12:]
print("\n".join(tail), flush=True)
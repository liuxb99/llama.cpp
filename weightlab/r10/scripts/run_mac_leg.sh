#!/bin/sh
# G-X-5 MAC leg runner (record id -u, memory cap, no su/root calls).
# Usage: sh run_mac_leg.sh <wl-driver-path> <model.gguf> [out.json]
# Run ON the Mac Studio (or via ssh). Threshold: uid != 0; peak RSS <= 1 GiB.
set -eu
DRIVER="${1:?driver path}"
MODEL="${2:?model gguf}"
OUT="${3:-g_x5_mac.json}"

UID_VAL=$(id -u)
WHO=$(whoami)
IS_ROOT=$( [ "$UID_VAL" -eq 0 ] && echo true || echo false )

# memory cap context (macOS has no cgroups; record total RAM)
TOTAL_RAM=$(sysctl -n hw.memsize 2>/dev/null || echo 0)

# peak RSS of the driver process while it serves one infer op
# (GNU time not guaranteed on macOS; use ps sampling around a python driver)
python3 - "$DRIVER" "$MODEL" "$OUT" <<'PYEOF'
import json, subprocess, sys, time
driver, model, out = sys.argv[1], sys.argv[2], sys.argv[3]
p = subprocess.Popen([driver, "--model", model, "--ctx", "2048", "--threads", "4"],
                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
peak = 0
# wait READY
while True:
    line = p.stdout.readline()
    if not line: break
    ev = json.loads(line)
    if ev.get("op") == "ready" or "n_expert" in json.dumps(ev): break
p.stdin.write(json.dumps({"op": "engine.infer", "prompt": "The capital of France is",
                          "n_predict": 16, "temperature": 0.0, "seed": 42}).encode() + b"\n")
p.stdin.flush()
t0 = time.time()
while time.time() - t0 < 300:
    r = subprocess.run(["ps", "-o", "rss=", "-p", str(p.pid)], capture_output=True, text=True)
    if r.stdout.strip():
        peak = max(peak, int(r.stdout.strip()) * 1024)  # ps rss is KiB
    if p.poll() is not None: break
    time.sleep(0.2)
resp = None
try:
    resp = json.loads(p.stdout.readline() or b"null")
except Exception:
    pass
p.stdin.write(b'{"op":"quit"}\n'); p.stdin.flush()
p.wait(timeout=30)
json.dump({"peak_rss_bytes": peak, "infer_ok": bool(resp and resp.get("ok"))},
          open(out, "w"), indent=1)
print("PEAK_RSS_BYTES", peak)
PYEOF

cat > /tmp/gx5_mac_summary.json <<EOF
{"leg": "MAC", "uid": $UID_VAL, "who": "$WHO", "is_root": $IS_ROOT,
 "total_ram_bytes": $TOTAL_RAM, "peak_rss_source": "ps sampling",
 "status": "RUN_ON_MAC_STUDIO"}
EOF
echo "WROTE $OUT + /tmp/gx5_mac_summary.json"
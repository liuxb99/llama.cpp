#!/bin/sh
# G-X-5 AND (Android) leg runner: record id -u, memory cap, no su/root calls.
# Usage: sh run_android_leg.sh [serial]
# Threshold: uid != 0; peak RSS <= 1 GiB per process.
set -eu
SERIAL="${1:-}"
ADB="adb"
[ -n "$SERIAL" ] && ADB="adb -s $SERIAL"

# 1. identity: uid must not be 0 (root); no su calls in the test flow
UID_VAL=$($ADB shell id -u | tr -d '\r')
WHO=$($ADB shell id | tr -d '\r')
IS_ROOT=$( [ "$UID_VAL" = "0" ] && echo true || echo false )

# 2. memory cap: record device total RAM + any cgroup limit visible
TOTAL_MEM=$($ADB shell cat /proc/meminfo 2>/dev/null | grep MemTotal | tr -d '\r' || echo "unknown")
CGROUP_LIMIT=$($ADB shell cat /sys/fs/cgroup/memory.max 2>/dev/null | tr -d '\r' || echo "none")

# 3. no su/root: verify the test app runs as the app uid, not via su
RUN_AS=$($ADB shell "ps -A -o USER,PID,NAME 2>/dev/null | grep -E 'wl|weightlab' || echo 'not-running'")

# 4. peak RSS of the weightlab process under test (if running)
PEAK_KB=$($ADB shell "dumpsys meminfo com.weightlab.driver 2>/dev/null | grep 'TOTAL PSS' || echo 0")

cat <<EOF
{"leg": "AND", "uid": $UID_VAL, "identity": "$WHO", "is_root": $IS_ROOT,
 "meminfo_total": "$TOTAL_MEM", "cgroup_memory_max": "$CGROUP_LIMIT",
 "process_state": "$RUN_AS", "meminfo_pss": "$PEAK_KB",
 "threshold": "uid != 0 AND peak RSS <= 1 GiB"}
EOF
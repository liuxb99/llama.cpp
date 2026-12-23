"""Independent process-safety regression tests (rule 9).

Coverage: self-protection, parent-child, same-name processes, PID reuse,
parallel tasks, active lease, dry-run gating, graceful-timeout-keep.
Runs alongside a busy W2 suite (spawns only small idle python processes).

Usage: python test_proc_safety.py   (exit 0 = all pass)
"""
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import proc_safety as ps  # noqa: E402

TASK = "pstest-" + str(os.getpid())
TASK2 = TASK + "-b"
RESULTS = []
SLEEP = "import time; time.sleep(600)"


def check(name, ok, detail=""):
    RESULTS.append((name, bool(ok), detail))
    print(("PASS " if ok else "FAIL ") + name + ((" | " + str(detail)) if detail else ""))


def spawn():
    p = subprocess.Popen([sys.executable, "-c", SLEEP])
    time.sleep(1.5)
    return p


def alive(pid):
    return pid in ps.cim()


# ---------------------------------------------------------------- 0. protected list
for hay, want in [
    ({"name": "python.exe", "cmdline": "python -m hermes_cli.main gateway run", "exe": ""}, True),
    ({"name": "python.exe", "cmdline": "python -m browser_harness.daemon", "exe": ""}, True),
    ({"name": "ChatGPT.exe", "cmdline": "", "exe": "C:/x/ChatGPT.exe"}, True),
    ({"name": "tailscaled.exe", "cmdline": "", "exe": ""}, True),
    ({"name": "mstsc.exe", "cmdline": "", "exe": ""}, True),
    ({"name": "RustDesk_service.exe", "cmdline": "", "exe": ""}, True),
    ({"name": "wl-driver.exe", "cmdline": "wl-driver.exe --model D:/GGUF/x.gguf", "exe": ""}, False),
    ({"name": "python.exe", "cmdline": "python w2_acceptance.py --out D:/tmp", "exe": ""}, False),
]:
    check(f"protected-match[{hay['name'] or hay['cmdline'][:30]}]",
          ps.is_protected(hay) == want, hay.get("cmdline", "")[:60])

# ---------------------------------------------------------------- 1. self-protection (real gateway)
table = ps.cim()
gw = [pid for pid, i in table.items() if "gateway run" in (i["cmdline"] or "")]
if gw:
    gwpid = gw[0]
    ps.register(gwpid, TASK, "tester", state=ps.STATE_IDLE)  # idle BUT protected
    plan = ps.plan_cleanup(TASK)
    row = [x for x in plan if x["pid"] == gwpid]
    check("self-protection: gateway appears in plan", bool(row))
    check("self-protection: gateway reason=protected",
          row and any("protected" in r for r in row[0]["reasons"]))
    _, res = ps.cleanup(TASK, dry_run=False, graceful_timeout=3)
    check("self-protection: gateway STILL ALIVE after cleanup", alive(gwpid))
    check("self-protection: gateway not force-killed",
          not any(r["pid"] == gwpid and r.get("exited") for r in res))
else:
    check("self-protection: gateway pid found in CIM", False, "no 'gateway run' process")

# ---------------------------------------------------------------- 2. same-name discrimination
a = spawn()
b = spawn()  # identical exe/cmdline as a
ps.register(a.pid, TASK, "tester", state=ps.STATE_IDLE)
# b deliberately NOT registered under TASK (belongs to nobody / other task)
plan = ps.plan_cleanup(TASK)
targets = [x["pid"] for x in plan if any(r.startswith("target") for r in x["reasons"])]
check("same-name: only registered pid targeted", targets == [a.pid], f"targets={targets}")
_, res = ps.cleanup(TASK, dry_run=False, graceful_timeout=3)
check("same-name: unregistered same-name process untouched", alive(b.pid))

# ---------------------------------------------------------------- 3. PID-reuse identity check
c = spawn()
ps.register(c.pid, TASK, "tester", state=ps.STATE_IDLE)
# simulate PID reuse: rewrite recorded creation time to an old value
ps._lock()
try:
    entries = ps._read()
    for e in entries:
        if e["pid"] == c.pid and e.get("task_id") == TASK:
            e["creation"] = "12/01/2020 01:00:00 AM"
    ps._write(entries)
finally:
    ps._unlock()
ok, why = ps.verify([e for e in ps._read() if e["pid"] == c.pid][0])
check("pid-reuse: verify rejects creation mismatch", not ok and "pid-reuse" in why, why)
plan = ps.plan_cleanup(TASK)
row = [x for x in plan if x["pid"] == c.pid]
check("pid-reuse: cleanup skips mismatched identity",
      row and any("pid-reuse" in r for r in row[0]["reasons"]))

# ---------------------------------------------------------------- 4. parallel tasks
d = spawn()
e = spawn()
ps.register(d.pid, TASK2, "tester2", state=ps.STATE_IDLE)
ps.register(e.pid, TASK, "tester", state=ps.STATE_IDLE)
plan = ps.plan_cleanup(TASK)
targets = [x["pid"] for x in plan if any(r.startswith("target") for r in x["reasons"])]
check("parallel: cleanup(TASK) targets only TASK's pid", e.pid in targets and d.pid not in targets)
check("parallel: other task's process alive before", alive(d.pid))

# ---------------------------------------------------------------- 5. active lease
f = spawn()
ps.register(f.pid, TASK, "tester", state=ps.STATE_RUNNING)  # busy -> protected
plan = ps.plan_cleanup(TASK)
row = [x for x in plan if x["pid"] == f.pid]
check("active-lease: running process skipped",
      row and any("active-lease" in r for r in row[0]["reasons"]))
ps.set_state(f.pid, ps.STATE_IDLE)
plan = ps.plan_cleanup(TASK)
row = [x for x in plan if x["pid"] == f.pid]
check("active-lease: idle process targetable after state change",
      row and any(r.startswith("target") for r in row[0]["reasons"]))

# ---------------------------------------------------------------- 6. parent-child (no tree kill)
parent = subprocess.Popen(
    [sys.executable, "-c",
     "import subprocess,sys,time;"
     "subprocess.Popen([sys.executable,'-c','import time;time.sleep(600)']);"
     "time.sleep(600)"])
time.sleep(2.0)
children = [pid for pid, i in ps.cim().items() if i["ppid"] == str(parent.pid)]
ps.register(parent.pid, TASK, "tester", state=ps.STATE_IDLE)
plan = ps.plan_cleanup(TASK)
targets = [x["pid"] for x in plan if any(r.startswith("target") for r in x["reasons"])]
check("parent-child: parent targeted, child not auto-targeted",
      parent.pid in targets and not (set(children) & set(targets)))
ps.cleanup(TASK, dry_run=False, graceful_timeout=3)
time.sleep(1.0)
child_alive = any(alive(cpid) for cpid in children)
check("parent-child: cleanup did NOT tree-kill child", child_alive or not children,
      f"children={children} alive={child_alive}")

# ---------------------------------------------------------------- 7. dry-run default + execute gating
g = spawn()
ps.register(g.pid, TASK, "tester", state=ps.STATE_IDLE)
plan1, res1 = ps.cleanup(TASK, dry_run=True)   # default: must not kill
check("dry-run: nothing exited in dry-run mode", all(not r.get("exited") for r in res1) and alive(g.pid))
plan2, res2 = ps.cleanup(TASK, dry_run=False)  # explicit execute
check("execute: targets actually processed", any(r["pid"] == g.pid for r in res2))

# ---------------------------------------------------------------- 8. graceful-timeout => kept (rule 7)
# console python ignores WM_CLOSE -> taskkill w/o /F leaves it alive -> must be
# recorded 'kept-after-timeout', NOT escalated to /F, and left running.
h = spawn()
ps.register(h.pid, TASK, "tester", state=ps.STATE_IDLE)
plan3, res3 = ps.cleanup(TASK, dry_run=False, graceful_timeout=3)
row3 = [r for r in res3 if r["pid"] == h.pid]
if row3:
    entries = [e for e in ps._read() if e["pid"] == h.pid and not e.get("closed")]
    closed = [e for e in ps._read() if e["pid"] == h.pid and e.get("closed")]
    kept = closed and closed[0]["closed"] == "kept-after-timeout"
    check("graceful-timeout: recorded kept-after-timeout (or exited gracefully)",
          kept or row3[0].get("exited"),
          f"closed={[e.get('closed') for e in closed]}")
else:
    check("graceful-timeout: target was processed", False, "no result row")

# ---------------------------------------------------------------- summary
ps.purge(TASK)
ps.purge(TASK2)
n_pass = sum(1 for _, ok, _ in RESULTS if ok)
n_fail = len(RESULTS) - n_pass
print(f"\n== PROC-SAFETY REGRESSION: {n_pass}/{len(RESULTS)} PASS, {n_fail} FAIL ==")
for name, ok, detail in RESULTS:
    if not ok:
        print("  FAILED:", name, "|", detail)
sys.exit(0 if n_fail == 0 else 1)
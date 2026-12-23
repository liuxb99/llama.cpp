"""Shared process-safety module — Hermes permanent engineering rule (top priority).

Enforces, in code (not just prompt):
  1. Permanent protected list: Hermes / Hermes Gateway / ChatGPT / RDC (RustDesk,
     mstsc) / Tailscale and their necessary services — never terminated.
  2. No bulk kills by process name (taskkill /IM, Stop-Process -Name forbidden).
  3. Managed process ledger: pid, creation time, exe path, parent, task id,
     lease (owner + state + expiry), work state.
  4. Cleanup targets ONLY processes this task explicitly created, that are idle
     (lease state idle/done), and whose identity re-verifies (pid + creation
     time + exe path) — PID-reuse safe.
  5. Everything under acceptance/inference/compilation/download or used by
     another agent is protected (active lease / running state).
  6. Cleanup is dry-run first: targets + reasons listed; unknown ownership => skip.
  7. Graceful exit preferred (taskkill WITHOUT /F); on timeout the process is
     recorded and KEPT (never escalated to /F by this module).

Ledger: %LOCALAPPDATA%\\hermes\\proc_ledger\\ledger.json (mkdir-based lock).
CLI:
  python proc_safety.py audit
  python proc_safety.py ledger
  python proc_safety.py cleanup <task_id> [--execute]
"""
import datetime
import json
import os
import subprocess
import sys
import time

HERMES_DIR = os.path.join(os.environ.get("LOCALAPPDATA", os.path.expanduser("~")), "hermes")
LEDGER_DIR = os.path.join(HERMES_DIR, "proc_ledger")
LEDGER = os.path.join(LEDGER_DIR, "ledger.json")
LOCK_DIR = LEDGER_DIR + ".lock"

# Rule 1: permanent protected list. LESSON (2026-12-24 regression): the Hermes
# interpreter itself lives under ...\hermes\tools\..., so matching "hermes"
# against the EXE PATH would mark every python process protected. Match the
# process ROLE: cmdline substrings for services, exe/name substrings for apps.
PROTECTED_CMD_SUBSTRINGS = (
    "hermes",            # hermes_cli, gateway run, kernel runner cmdlines
    "gateway",           # hermes gateway
    "browser_harness",   # browser daemon
    "kernel_runner",     # hermes kernel runner
    "chatgpt",
    "rustdesk",
    "mstsc",
    "tailscale",
)
PROTECTED_EXE_SUBSTRINGS = (
    "chatgpt",           # ChatGPT desktop app
    "rustdesk",          # RDC (RustDesk)
    "mstsc",             # RDC (Remote Desktop Connection)
    "tailscale",         # Tailscale client/services
)
PROTECTED_NAME_SUBSTRINGS = (
    "chatgpt", "rustdesk", "mstsc", "tailscale",
)

# Lease/work states.
STATE_RUNNING = "running"   # actively working -> protected (rule 5)
STATE_IDLE = "idle"         # created, alive, no work -> cleanable
STATE_DONE = "done"         # finished work, possibly still alive -> cleanable


def _now():
    return datetime.datetime.now().isoformat(timespec="seconds")


# ---------------------------------------------------------------- ledger I/O
def _lock(timeout=30):
    os.makedirs(LEDGER_DIR, exist_ok=True)
    deadline = time.time() + timeout
    while True:
        try:
            os.mkdir(LOCK_DIR)
            return
        except FileExistsError:
            try:
                if time.time() - os.path.getmtime(LOCK_DIR) > 60:  # stale lock
                    os.rmdir(LOCK_DIR)
                    continue
            except OSError:
                pass
            if time.time() > deadline:
                raise TimeoutError("proc_ledger lock timeout")
            time.sleep(0.2)


def _unlock():
    try:
        os.rmdir(LOCK_DIR)
    except OSError:
        pass


def _read():
    if not os.path.exists(LEDGER):
        return []
    try:
        with open(LEDGER, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return []


def _write(entries):
    tmp = LEDGER + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(entries, f, indent=1, ensure_ascii=False)
    os.replace(tmp, LEDGER)


# ---------------------------------------------------------------- live table
def cim():
    """Live process table: pid -> {name, ppid, creation, exe, cmdline}.
    Single PowerShell CIM call; CreationDate kept as machine-consistent string
    (used verbatim for PID-reuse identity comparison)."""
    ps = (
        "Get-CimInstance Win32_Process | Select-Object ProcessId,Name,"
        "ParentProcessId,CreationDate,ExecutablePath,CommandLine | "
        "ConvertTo-Json -Compress"
    )
    r = subprocess.run(["powershell", "-NoProfile", "-Command", ps],
                       capture_output=True, timeout=180)
    txt = r.stdout.decode("utf-8", "replace").strip()
    table = {}
    if not txt:
        return table
    try:
        data = json.loads(txt)
    except Exception:
        return table
    if isinstance(data, dict):
        data = [data]
    for row in data:
        try:
            pid = int(row["ProcessId"])
        except (TypeError, KeyError):
            continue
        cd = row.get("CreationDate")
        table[pid] = {
            "name": row.get("Name") or "",
            "ppid": str(row.get("ParentProcessId") or ""),
            "creation": str(cd) if cd is not None else "",
            "exe": row.get("ExecutablePath") or "",
            "cmdline": row.get("CommandLine") or "",
        }
    return table


# ---------------------------------------------------------------- rules
def is_protected(info):
    r"""Rule 1+2: protected list check — ROLE match (cmdline for services,
    exe/name for apps). LESSON (regression v2): CIM CommandLine repeats the
    full exe path as argv[0], so a bare 'hermes' substring match against the
    raw cmdline marks EVERY interpreter process protected (...\hermes\tools\
    ...\python.exe). Strip the exe path out of the haystack first: install
    path is not the process role; only the ARGUMENTS define the role."""
    cmd = (info.get("cmdline") or "").lower()
    exe = (info.get("exe") or "").lower()
    name = (info.get("name") or "").lower()
    if exe:
        cmd = cmd.replace(exe, " ")
    if any(s in cmd for s in PROTECTED_CMD_SUBSTRINGS):
        return True
    if any(s in exe for s in PROTECTED_EXE_SUBSTRINGS):
        return True
    if any(s in name for s in PROTECTED_NAME_SUBSTRINGS):
        return True
    return False


def lease_active(entry):
    """Rule 5: running state or unexpired lease => protected."""
    st = entry.get("lease_state")
    if st == STATE_RUNNING:
        return True
    if st in (STATE_IDLE, STATE_DONE):
        return False
    exp = entry.get("lease_expires")
    return bool(exp and exp > time.time())


def verify(entry, table=None):
    """Rule 4: identity re-verification — pid alive + creation match + exe match."""
    table = table if table is not None else cim()
    info = table.get(entry["pid"])
    if info is None:
        return False, "pid-not-live"
    if entry.get("creation") and info["creation"] != entry["creation"]:
        return False, "pid-reuse(creation-mismatch)"
    if entry.get("exe") and info["exe"] and \
            os.path.normcase(info["exe"]) != os.path.normcase(entry["exe"]):
        return False, "exe-mismatch"
    return True, "ok"


# ---------------------------------------------------------------- API
def register(pid, task_id, lease_owner, state=STATE_RUNNING,
             lease_seconds=None, notes=""):
    """Rule 3: record a process in the ledger with full identity + lease."""
    pid = int(pid)
    info = cim().get(pid)
    if info is None:
        raise ValueError(f"pid {pid} not live — cannot register")
    _lock()
    try:
        entries = _read()
        entries.append({
            "pid": pid,
            "creation": info["creation"],
            "name": info["name"],
            "exe": info["exe"],
            "ppid": info["ppid"],
            "cmdline": info["cmdline"][:400],
            "task_id": task_id,
            "lease_owner": lease_owner,
            "lease_state": state,
            "lease_expires": (time.time() + lease_seconds) if lease_seconds else None,
            "started": _now(),
            "closed": None,
            "closed_at": None,
            "notes": notes,
        })
        _write(entries)
    finally:
        _unlock()
    return pid


def launch(cmd, task_id, lease_owner, cwd=None, state=STATE_RUNNING, notes=""):
    """Rule 3: start a process AND register it (the only blessed launch path)."""
    p = subprocess.Popen(cmd, cwd=cwd)
    time.sleep(1.5)
    try:
        register(p.pid, task_id, lease_owner, state=state, notes=notes)
    except ValueError:
        pass  # extremely short-lived; ledger entry optional
    return p


def set_state(pid, state):
    _lock()
    try:
        entries = _read()
        for e in entries:
            if e["pid"] == int(pid) and not e.get("closed"):
                e["lease_state"] = state
        _write(entries)
    finally:
        _unlock()


def plan_cleanup(task_id, table=None):
    """Rule 6: dry-run plan — every open entry of this task with target/skip reasons."""
    table = table if table is not None else cim()
    entries = _read()
    plan = []
    for e in entries:
        if e.get("closed") or e.get("task_id") != task_id:
            continue
        info = table.get(e["pid"])
        if info is None:
            plan.append({"pid": e["pid"], "name": e["name"],
                         "reasons": ["skip:pid-not-live"]})
            continue
        ok, why = verify(e, table)
        if not ok:
            reasons = [f"skip:{why}"]
        elif is_protected(info):
            reasons = ["skip:protected"]
        elif lease_active(e):
            reasons = ["skip:active-lease"]
        elif e.get("lease_state") not in (STATE_IDLE, STATE_DONE):
            reasons = [f"skip:state={e.get('lease_state')}"]
        else:
            reasons = ["target:graceful-taskkill"]
        plan.append({"pid": e["pid"], "name": info["name"], "reasons": reasons})
    return plan


def cleanup(task_id, dry_run=True, graceful_timeout=15):
    """Rule 6+7: dry-run plan first; with dry_run=False execute graceful
    taskkill (NO /F) on targets only; timeout => record 'kept-after-timeout'
    and leave the process alive (never escalated to forced kill)."""
    plan = plan_cleanup(task_id)
    if dry_run:
        return plan, []
    results = []
    for item in plan:
        if not any(r.startswith("target") for r in item["reasons"]):
            continue
        pid = item["pid"]
        try:
            subprocess.run(["taskkill", "/PID", str(pid)],
                           capture_output=True, timeout=30)
        except Exception as exc:
            results.append({"pid": pid, "exited": False, "error": str(exc)[:80]})
            continue
        deadline = time.time() + graceful_timeout
        gone = pid not in cim()
        while not gone and time.time() < deadline:
            time.sleep(1.0)
            gone = pid not in cim()
        _lock()
        try:
            entries = _read()
            for e in entries:
                if e["pid"] == pid and e.get("task_id") == task_id and not e.get("closed"):
                    e["closed"] = "graceful" if gone else "kept-after-timeout"
                    e["closed_at"] = _now()
            _write(entries)
        finally:
            _unlock()
        results.append({"pid": pid, "exited": gone})
    return plan, results


def purge(task_id):
    """Remove (not close) all ledger rows of a task — for test hygiene."""
    _lock()
    try:
        entries = _read()
        kept = [e for e in entries if e.get("task_id") != task_id]
        _write(kept)
    finally:
        _unlock()


def audit():
    """Rule 3+4 health view: open ledger rows, stale rows (pid gone),
    and live processes not covered by any open ledger row (informational)."""
    table = cim()
    entries = _read()
    open_rows = [e for e in entries if not e.get("closed")]
    stale = [(e["pid"], e["name"], e["task_id"]) for e in open_rows if e["pid"] not in table]
    covered = {e["pid"] for e in open_rows}
    unledgered = [pid for pid in table if pid not in covered]
    return {
        "live_processes": len(table),
        "ledger_open_rows": len(open_rows),
        "stale_rows": stale,
        "unledgered_live_pids_sample": unledgered[:20],
        "rows": [(e["pid"], e["name"], e["task_id"], e["lease_state"]) for e in open_rows],
    }


# ---------------------------------------------------------------- CLI
def _main(argv):
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0
    cmd = argv[0]
    if cmd == "audit":
        print(json.dumps(audit(), indent=1, ensure_ascii=False))
    elif cmd == "ledger":
        print(json.dumps(_read(), indent=1, ensure_ascii=False))
    elif cmd == "cleanup" and len(argv) >= 2:
        task = argv[1]
        execute = "--execute" in argv[2:]
        plan, results = cleanup(task, dry_run=not execute)
        print("PLAN:")
        for p in plan:
            print(f"  pid={p['pid']} {p['name']} -> {p['reasons']}")
        if results:
            print("RESULTS:", json.dumps(results))
        if not plan:
            print("  (no open ledger rows for task", task, ")")
    else:
        print(__doc__)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(_main(sys.argv[1:]))
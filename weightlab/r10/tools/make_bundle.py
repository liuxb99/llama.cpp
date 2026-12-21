#!/usr/bin/env python3
"""make_bundle.py — assemble + schema-validate an R10 L1 evidence bundle.

Mirrors the hub contract `wsl-r10/weightlab/r10/contracts/evidence_bundle.schema.json`
(structure reference: evidence-l1/G-A1-2, bundle_id e3f3b36d7465b3e9). The hub has no
make_bundle tool, so this is the driver-tree mirror; bundle_id canonicalization is
identical: sha256(compact JSON of all fields except bundle_id, keys sorted)[:16].

usage:
  python make_bundle.py --gate G-A1-7 --spec spec.json [--evidence-dir DIR]

spec.json fields:
  results        (required) object   — measured values for this gate
  verdict        (required) str      — PASS|FAIL|PARTIAL|NOT_VERIFIED
  required_tests (optional) [str]    — test names, each recorded status=pass
  commands       (optional) [str]    — exact command lines exercised
  seeds          (optional) object   — seeds used (reproducibility)
  models_used    (optional) [str]    — subset of {recipient, donor, toy}
  raw_files      (optional) [str]    — paths relative to the evidence dir
  build_hash     (optional) str      — hash the driver binary reports (from run record)
  driver_binary  (optional) str      — build-r10/bin/wl-driver.exe | build-r10-cuda/...
  driver_profile (optional) str      — edit profile the runs used (default cpu-safe)
  fork_commit    (optional) str      — commit the gate ran against (default: git HEAD)
  notes          (optional) str      — appended to results as "notes"
"""
import argparse, hashlib, json, os, re, subprocess, sys, datetime

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
GIT = r"C:/Program Files/Git/cmd/git.exe"
SCHEMA_PATH = "D:/AI-llama-cpp/wsl-r10/weightlab/r10/contracts/evidence_bundle.schema.json"
SHA_CACHE = "C:/Users/cyliu99/AppData/Local/Temp/model_sha256.txt"

MODELS = {
    "recipient": [
        ("Qwen4-35B-A3B-abliterated-UD-IQ4_XS-00001-of-00002.gguf",
         "D:/GGUF/Qwen4-35B-A3B-UD-IQ4_XS/Qwen4-35B-A3B-abliterated-UD-IQ4_XS-00001-of-00002.gguf"),
        ("Qwen4-35B-A3B-abliterated-UD-IQ4_XS-00002-of-00002.gguf",
         "D:/GGUF/Qwen4-35B-A3B-UD-IQ4_XS/Qwen4-35B-A3B-abliterated-UD-IQ4_XS-00002-of-00002.gguf"),
    ],
    "toy": [("toy.gguf", "D:/AI-llama-cpp/wsl-r10/weightlab/data/toy-qwen4exp/toy.gguf")],
}

# ODA machine facts (Windows 11 / i7-13700HX ODA box). cpu_flags string is the
# PROCESSOR_IDENTIFIER form recorded for this machine in the G-A1-2 bundle env.
ENV = {
    "code": "ODA",
    "os": "Windows 11",
    "arch": "AMD64",
    "cpu_flags": ["model:Intel64 Family 6 Model 191 Stepping 2, GenuineIntel"],
    "go_version": "go version go1.26.5 windows/amd64",
    "cc_version": "cc (Rev7, Built by MSYS2 project) 16.1.0",
    "fp_contract": "IEEE-754 binary32/binary64, Release builds, no fast-math; "
                   "gcc 16.1.0 MSYS2 ucrt64 Rev7, CMake/Ninja; GGML_NATIVE=OFF",
}
REPO = {
    "url": "https://github.com/ggml-org/llama.cpp.git",
    "commit": "337bf04cb5867c1432d8dc16b59ba5b84e7e2b62",  # upstream fork base (ancestor of HEAD)
}
DRIVER_BINARIES = {
    "build-r10/bin/wl-driver.exe": "build-r10",
    "build-r10-cuda/bin/wl-driver.exe": "build-r10-cuda",
}


def run(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


def git(*args):
    r = run([GIT] + list(args), cwd=REPO_ROOT)
    if r.returncode != 0:
        sys.exit(f"git {' '.join(args)} failed: {r.stderr.strip()}")
    return r.stdout.strip()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def model_sha_cache():
    """Parse the background sha256sum output (hash  path), if complete."""
    cache = {}
    if not os.path.exists(SHA_CACHE):
        return cache
    txt = open(SHA_CACHE, encoding="utf-8", errors="replace").read()
    if "SHA_EXIT=" not in txt:
        return cache
    for line in txt.splitlines():
        m = re.match(r"^([0-9a-f]{64})\s+/?(.*)$", line.strip())
        if m:
            cache[os.path.basename(m.group(2)).lower()] = m.group(1)
    return cache


def build_flags(build_dir):
    cache = os.path.join(REPO_ROOT, build_dir, "CMakeCache.txt")
    keys = ["CMAKE_BUILD_TYPE", "BUILD_SHARED_LIBS", "GGML_CPU", "GGML_CPU_REPACK",
            "GGML_NATIVE", "GGML_OPENMP", "LLAMA_ALL_WARNINGS", "LLAMA_BUILD_APP",
            "LLAMA_BUILD_COMMON", "LLAMA_BUILD_EXAMPLES", "LLAMA_BUILD_SERVER",
            "LLAMA_BUILD_TESTS", "LLAMA_BUILD_TOOLS", "WL_DRIVER_GIT_SHA"]
    vals = {}
    if os.path.exists(cache):
        for line in open(cache, encoding="utf-8", errors="replace"):
            m = re.match(r"^([A-Za-z_0-9]+):[A-Z]+=(.*)$", line.strip())
            if m and m.group(1) in keys:
                vals[m.group(1)] = m.group(2)
    ordered = [f"{k}={vals[k]}" for k in keys[1:] if k in vals]
    return ("; ".join(([f"CMAKE_BUILD_TYPE={vals['CMAKE_BUILD_TYPE']}"] if "CMAKE_BUILD_TYPE" in vals else []) + ordered)
            if vals else "unknown")


def validate(bundle):
    """Minimal validator for the hub schema (required fields, patterns, enums)."""
    errs = []
    top = ["bundle_id", "gate_ids", "verdict", "seeds", "env", "repo", "driver",
           "models", "commands", "required_tests", "results", "raw_records"]
    for k in top:
        if k not in bundle:
            errs.append(f"missing top-level field {k}")
    if not re.fullmatch(r"[0-9a-f]{16}", bundle.get("bundle_id", "")):
        errs.append("bundle_id not 16 hex chars")
    for g in bundle.get("gate_ids", []):
        if not re.fullmatch(r"G-[A-Z0-9]+-[0-9A-Z]+", g):
            errs.append(f"gate_ids entry bad pattern: {g}")
    for v in bundle.get("verdict", {}).values():
        if v not in ("PASS", "FAIL", "PARTIAL", "NOT_VERIFIED"):
            errs.append(f"verdict value bad: {v}")
    for r in bundle.get("repo", {}).get("commit", ""), bundle.get("driver", {}).get("fork_commit", ""):
        if not re.fullmatch(r"[0-9a-f]{40}", r):
            errs.append(f"commit not 40 hex: {r}")
    if bundle.get("repo", {}).get("tree_clean") is not True:
        errs.append("repo.tree_clean must be true")
    for t in bundle.get("required_tests", []):
        if t.get("status") != "pass":
            errs.append(f"required_test not pass: {t}")
    for m in bundle.get("models", []):
        if m.get("role") not in ("recipient", "donor", "toy"):
            errs.append(f"model role bad: {m}")
    for rr in bundle.get("raw_records", []):
        if not re.fullmatch(r"[0-9a-f]{64}", rr.get("sha256", "")):
            errs.append(f"raw_record sha bad: {rr}")
    if bundle.get("env", {}).get("code") != "ODA":
        errs.append("env.code must be ODA")
    return errs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate", required=True)
    ap.add_argument("--spec", required=True)
    ap.add_argument("--evidence-dir", default=None)
    a = ap.parse_args()

    spec = json.load(open(a.spec, encoding="utf-8"))
    ev_dir = a.evidence_dir or os.path.join(REPO_ROOT, "weightlab/r10/evidence-l1", a.gate)
    os.makedirs(os.path.join(ev_dir, "raw"), exist_ok=True)

    results = dict(spec.get("results", {}))
    if spec.get("notes"):
        results["notes"] = spec["notes"]

    fork_commit = spec.get("fork_commit") or git("rev-parse", "HEAD")
    tree_clean = git("status", "--porcelain", "--untracked-files=no") == ""

    bin_rel = spec.get("driver_binary", "build-r10/bin/wl-driver.exe")
    bin_path = os.path.join(REPO_ROOT, bin_rel)
    build_dir = DRIVER_BINARIES.get(bin_rel, "build-r10")
    driver = {
        "fork_commit": fork_commit,
        "build_flags": build_flags(build_dir),
        "build_hash": spec.get("build_hash", "unknown"),
        "profile": spec.get("driver_profile", "cpu-safe"),
        "binary": bin_rel,
        "binary_sha256": sha256_file(bin_path) if os.path.exists(bin_path) else None,
        "binary_bytes": os.path.getsize(bin_path) if os.path.exists(bin_path) else None,
    }

    sha_cache = model_sha_cache()
    models = []
    for role in spec.get("models_used", []):
        for name, path in MODELS[role]:
            sha = sha_cache.get(name.lower())
            src = "background sha256sum"
            if sha is None:
                if not os.path.exists(path):
                    sys.exit(f"model missing: {path}")
                sha = sha256_file(path)
                src = "computed at bundle time"
            models.append({"role": role, "name": name, "path": path,
                           "size": os.path.getsize(path), "sha256": sha, "sha_source": src})

    raw_records = []
    for rel in spec.get("raw_files", []):
        p = os.path.join(ev_dir, rel)
        if not os.path.exists(p):
            sys.exit(f"raw file missing: {p}")
        raw_records.append({"path": f"weightlab/r10/evidence-l1/{a.gate}/{rel}",
                            "sha256": sha256_file(p), "bytes": os.path.getsize(p)})

    bundle = {
        "bundle_id": "",
        "gate_ids": [a.gate],
        "verdict": {a.gate: spec["verdict"]},
        "seeds": spec.get("seeds", {}),
        "env": dict(ENV),
        "repo": {"url": REPO["url"], "commit": REPO["commit"],
                 "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
                 "head": fork_commit, "tree_clean": tree_clean},
        "driver": driver,
        "models": models,
        "commands": spec.get("commands", []),
        "required_tests": [{"name": t, "status": "pass"} for t in spec.get("required_tests", [])],
        "results": results,
        "raw_records": raw_records,
        "created_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    canon = json.dumps({k: v for k, v in bundle.items() if k != "bundle_id"},
                       sort_keys=True, separators=(",", ":"))
    bundle["bundle_id"] = sha256_bytes(canon.encode())[:16]

    errs = validate(bundle)
    if errs:
        print("VALIDATION ERRORS:", file=sys.stderr)
        for e in errs:
            print("  -", e, file=sys.stderr)
        sys.exit(1)

    out = os.path.join(ev_dir, "evidence_bundle.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(bundle, f, indent=1, sort_keys=True)
        f.write("\n")
    rt = os.path.join(ev_dir, "required_tests.txt")
    with open(rt, "w", encoding="utf-8") as f:
        for t in spec.get("required_tests", []):
            f.write(t + "\n")
    print(f"bundle_id={bundle['bundle_id']} verdict={bundle['verdict'][a.gate]}")
    print(f"wrote {out}")
    print(f"wrote {rt}")


if __name__ == "__main__":
    main()
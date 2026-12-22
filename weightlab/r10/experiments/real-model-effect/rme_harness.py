#!/usr/bin/env python3
"""R10 REAL-MODEL-EFFECT pilot harness.

Drives the R10 wl-driver against the real Qwen4-35B-A3B GGUF, runs the pilot
question bank, scores answers with OBJECTIVE verifiers (number match,
true/false, go test, JSON schema), and records everything for the report.

Phases:
  baseline  - run all questions on the unmodified model
  edit      - apply a weight edit (expert transplant), re-run all questions
  rollback  - memory.clear, re-run all questions, verify bit-exact restoration

Protocol notes (hard-won, see probe12/probe14):
  - stderr MUST be drained on a thread or the pipe deadlocks.
  - The driver prints {"event":"ready",...} on stdout after model load;
    consume it before sending ops.
  - engine.infer request: prompt, n_predict, seed, temperature, reset,
    request_id. Response: pieces[], fingerprint, ms_per_token, steps[], ...

Usage:
  python rme_harness.py baseline [--out results/baseline.json]
  python rme_harness.py edit --tensor blk.0.ffn_gate_exps.weight --src 199 --dst 7 [--out results/edit_e7.json]
  python rme_harness.py rollback [--out results/rollback.json]
"""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
DRIVER = r"D:\AI-llama-cpp\llama-wl-r10-driver\build-r10\bin\wl-driver.exe"
MODEL = r"D:\GGUF\Qwen4-35B-A3B-UD-IQ4_XS\Qwen4-35B-A3B-abliterated-UD-IQ4_XS-00001-of-00002.gguf"
GGUF_PY = r"D:\AI-Design\llama.cpp\gguf-py"
SEED = 1337
TEMPERATURE = 0.0
NGPU = 0  # CPU-only for determinism; GPU idle anyway (35B IQ4_XS ~17.5GB > 8GB VRAM)
CTX = 4096
THREADS = 8


# ---------------------------------------------------------------- driver ----
class DriverSession:
    def __init__(self, edit_profile="cpu-safe"):
        cmd = [DRIVER, "--model", MODEL, "--edit-profile", edit_profile,
               "--mmap", "--ctx", str(CTX), "--threads", str(THREADS)]
        self.cmd = cmd
        self.t0 = time.time()
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.PIPE, text=True, encoding="utf-8",
                                     errors="replace", bufsize=1)
        self.stderr_lines = []
        self._t = threading.Thread(target=self._drain_stderr, daemon=True)
        self._t.start()
        # consume ready line
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError("driver died before ready: " + "\n".join(self.stderr_lines[-20:]))
        self.ready = json.loads(line)
        self.load_s = time.time() - self.t0

    def _drain_stderr(self):
        for line in self.proc.stderr:
            self.stderr_lines.append(line.rstrip("\n"))

    def send(self, op):
        self.proc.stdin.write(json.dumps(op) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError("driver died; stderr tail:\n" + "\n".join(self.stderr_lines[-30:]))
        return json.loads(line)

    def infer(self, prompt, n_predict, request_id):
        return self.send({"op": "engine.infer", "prompt": prompt,
                          "n_predict": n_predict, "seed": SEED,
                          "temperature": TEMPERATURE, "reset": True,
                          "request_id": request_id})

    def close(self):
        try:
            self.proc.stdin.close()
        except Exception:
            pass
        try:
            self.proc.wait(timeout=30)
        except Exception:
            self.proc.kill()


# ------------------------------------------------------------- verifiers ----
def v_number(text, expected, tol):
    # Objective rule: the expected answer must appear as a standalone number
    # in the response. Handles CoT + post-answer chatter/truncation. Question
    # bank design keeps expected values free of intermediate-value collisions.
    ms = [float(m) for m in re.findall(r"-?\d+(?:\.\d+)?", text)]
    if not ms:
        return False, "no number found in response"
    if float(expected).is_integer() and tol < 1:
        pat = r"(?<![\d.])" + re.escape(str(int(expected))) + r"(?!\d)"
        if re.search(pat, text):
            return True, f"expected {int(expected)} appears as standalone number"
        return False, f"expected {int(expected)} not found as standalone number"
    ok = any(abs(m - expected) <= tol for m in ms)
    return ok, (f"number within tol {tol} of {expected} found" if ok
                else f"no number within tol {tol} of {expected}")


def v_true_false(text, expected):
    tl = text.lower()
    it, iff = tl.find("true"), tl.find("false")
    if it == -1 and iff == -1:
        return False, "no true/false token found"
    first = "true" if (it != -1 and (iff == -1 or it < iff)) else "false"
    exp = str(expected).lower()
    return first == exp, f"first token '{first}' vs expected '{exp}'"


def extract_go(text):
    m = re.search(r"```(?:go)?\s*\n(.*?)```", text, re.S)
    if m:
        code = m.group(1)
    else:
        i = text.find("func ")
        if i == -1:
            return None
        code = text[i:]
    if "package " not in code:
        code = "package main\n\n" + code
    return code


def v_go_test(text, function, go_test_src):
    code = extract_go(text)
    if code is None:
        return False, "no Go code found in response", ""
    if not re.search(rf"func\s+{re.escape(function)}\s*[\[\(]", code):
        return False, f"function {function} not found in returned code", code
    # Verifier defect fix: prompts say "return ONLY the function", so models
    # legitimately omit imports. Auto-inject stdlib imports for identifiers
    # the code actually references (test standard unchanged: code must pass).
    stdlibs = ["errors", "strings", "fmt", "sort", "math", "regexp", "strconv",
               "bytes", "time", "unicode", "sync", "io", "os", "filepath"]
    needed = []
    for lib in stdlibs:
        if re.search(rf"\b{lib}\.", code) and not re.search(rf'"{lib}"', code):
            needed.append(lib)
    if needed:
        imp = "import (\n" + "".join(f'\t"{l}"\n' for l in sorted(needed)) + ")\n"
        m = re.search(r"^package\s+\w+\s*$", code, re.M)
        if m:
            code = code[:m.end()] + "\n\n" + imp + code[m.end():]
        else:
            code = "package main\n\n" + imp + "\n" + code
    tmp = tempfile.mkdtemp(prefix="rme_go_")
    try:
        with open(os.path.join(tmp, "go.mod"), "w") as f:
            f.write("module tmptest\n\ngo 1.21\n")
        with open(os.path.join(tmp, "solution.go"), "w") as f:
            f.write(code)
        with open(os.path.join(tmp, "solution_test.go"), "w") as f:
            f.write(go_test_src)
        r = subprocess.run(["go", "test", "./..."], cwd=tmp, capture_output=True,
                           text=True, timeout=120)
        out = (r.stdout + r.stderr).strip()
        return r.returncode == 0, f"go test exit={r.returncode}", out[-2000:]
    except subprocess.TimeoutExpired:
        return False, "go test timeout", ""
    finally:
        pass


def extract_json_obj(text):
    i = text.find("{")
    if i == -1:
        return None
    depth = 0
    in_str = False
    esc = False
    for j in range(i, len(text)):
        c = text[j]
        if esc:
            esc = False
            continue
        if c == "\\":
            esc = True
            continue
        if c == '"':
            in_str = not in_str
            continue
        if in_str:
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return text[i:j + 1]
    return None


def v_json_schema(text, keys, exact_keys, ranges, enums):
    raw = extract_json_obj(text)
    if raw is None:
        return False, "no JSON object found", ""
    try:
        obj = json.loads(raw)
    except Exception as e:
        return False, f"JSON parse error: {e}", raw[:500]
    if not isinstance(obj, dict):
        return False, "top level is not an object", raw[:500]
    problems = []
    if exact_keys:
        missing = [k for k in keys if k not in obj]
        extra = [k for k in obj if k not in keys]
        if missing:
            problems.append(f"missing keys {missing}")
        if extra:
            problems.append(f"extra keys {extra}")
    # keys may be a dict {name: type} (per-key type check) or a list (existence only)
    key_types = keys if isinstance(keys, dict) else {}
    for k, t in key_types.items():
        if k not in obj:
            continue
        v = obj[k]
        if t == "str" and not isinstance(v, str):
            problems.append(f"{k}: expected string, got {type(v).__name__}")
        if t == "int":
            if isinstance(v, bool) or not isinstance(v, int):
                problems.append(f"{k}: expected int, got {type(v).__name__}={v!r}")
    for k, (lo, hi) in (ranges or {}).items():
        if k in obj and isinstance(obj[k], (int, float)) and not (lo <= obj[k] <= hi):
            problems.append(f"{k}={obj[k]} outside [{lo},{hi}]")
    for k, allowed in (enums or {}).items():
        if k in obj and obj[k] not in allowed:
            problems.append(f"{k}={obj[k]!r} not in {allowed}")
    return (not problems), "; ".join(problems) if problems else "schema OK", raw[:500]


def _extract_code_block(text, lang_hints):
    """Pull a fenced code block (by language hint) or a bare function body."""
    for lang in lang_hints:
        m = re.search(r"```" + lang + r"\s*\n(.*?)```", text, re.S)
        if m:
            return m.group(1)
    m = re.search(r"```\s*\n(.*?)```", text, re.S)
    if m:
        return m.group(1)
    return None


def v_exact_contains(text, expected):
    """Objective containment. Single uppercase letter -> standalone token
    (word-boundary, case-sensitive). Otherwise case-insensitive substring;
    punctuation/space-normalized match when expected contains commas."""
    if re.fullmatch(r"[A-Z]", expected):
        if re.search(r"(?<![A-Za-z])" + expected + r"(?![A-Za-z])", text):
            return True, f"standalone token '{expected}' found"
        return False, f"standalone token '{expected}' not found"
    norm = re.sub(r"[\s,;]+", "", text).lower()
    target = re.sub(r"[\s,;]+", "", expected).lower()
    if target in norm:
        return True, f"normalized '{expected}' found"
    if expected.lower() in text.lower():
        return True, f"case-insensitive '{expected}' found"
    return False, f"'{expected}' not found"


def v_word_count(text, words, no_punctuation):
    toks = text.split()
    if len(toks) != words:
        return False, f"word count {len(toks)} != {words}"
    if no_punctuation:
        bad = [c for c in text if c in ".,!?;:\"'`()[]{}"]
        if bad:
            return False, f"punctuation present: {''.join(sorted(set(bad)))!r}"
    return True, f"{words} words, no punctuation"


def v_markdown_table(text, columns, data_rows):
    lines = [l.strip() for l in text.splitlines() if l.strip().startswith("|")]
    if len(lines) != data_rows + 2:
        return False, f"pipe-lines {len(lines)} != {data_rows + 2} (header+sep+data)"
    header_cells = [c.strip() for c in lines[0].strip("|").split("|")]
    if len(header_cells) != columns:
        return False, f"header has {len(header_cells)} cells, want {columns}"
    for l in lines[2:]:
        cells = [c.strip() for c in l.strip("|").split("|")]
        if len(cells) != columns:
            return False, f"data row {l!r} has {len(cells)} cells, want {columns}"
    sep = lines[1]
    if not re.fullmatch(r"\|(\s*:?-{2,}:?\s*\|)+", sep):
        return False, f"separator row malformed: {sep!r}"
    return True, f"table {columns}x{data_rows} OK"


def v_csv(text, header, rows):
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    if len(lines) != len(rows) + 1:
        return False, f"csv lines {len(lines)} != {len(rows) + 1}"
    got_header = [c.strip() for c in lines[0].split(",")]
    if got_header != header:
        return False, f"header {got_header} != {header}"
    for i, want in enumerate(rows):
        got = [c.strip() for c in lines[i + 1].split(",")]
        if got != want:
            return False, f"row {i + 1} {got} != {want}"
    return True, f"csv {len(rows)} rows OK"


def v_two_line(text, lines_want):
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    if len(lines) != len(lines_want):
        return False, f"non-empty lines {len(lines)} != {len(lines_want)}"
    for got, want in zip(lines, lines_want):
        if got != want:
            return False, f"line mismatch: got {got!r} want {want!r}"
    return True, "all lines exact"


def v_exact_lines(text, lines_want):
    return v_two_line(text, lines_want)


def _find_tool(name, *fallbacks):
    import shutil
    p = shutil.which(name)
    if p:
        return p
    for f in fallbacks:
        if os.path.exists(f):
            return f
    raise FileNotFoundError(f"{name} not found (tried {fallbacks})")


_TOOL_ENV = None


def _tool_env():
    """Env for compiler subprocesses with C:\\msys64\\ucrt64\\bin FIRST on PATH.

    The Hermes shell PATH carries a git-bundle mingw64\\bin ahead of the ucrt64
    bin; its older libgcc_s_seh-1/libzstd/zlib1 DLLs shadow the ones cc1plus
    needs, making g++/cc1plus fail silently (rc=1, empty stderr). Prepending
    the ucrt64 bin restores correct DLL resolution (verified 2026-12-22).
    """
    global _TOOL_ENV
    if _TOOL_ENV is None:
        env = dict(os.environ)
        env["PATH"] = r"C:\msys64\ucrt64\bin;" + env.get("PATH", "")
        _TOOL_ENV = env
    return _TOOL_ENV


def v_rust_test(text, function, rust_test_src):
    code = _extract_code_block(text, ["rust"])
    if code is None or f"fn {function}" not in code:
        return False, f"no Rust code with fn {function} found", ""
    # strip a user main() if present (test harness supplies its own)
    code = re.sub(r"\nfn main\s*\([^)]*\)\s*\{.*?\n\}\s*$", "\n", code, flags=re.S)
    tmp = tempfile.mkdtemp(prefix="rme_rs_")
    try:
        with open(os.path.join(tmp, "solution_body.rs"), "w") as f:
            f.write(code)
        with open(os.path.join(tmp, "solution_test.rs"), "w") as f:
            f.write(rust_test_src)
        rustc = _find_tool("rustc", os.path.expanduser("~/.cargo/bin/rustc.exe"))
        exe = os.path.join(tmp, "sol_test.exe")
        r = subprocess.run([rustc, "--test", "solution_test.rs", "-o", exe],
                           cwd=tmp, capture_output=True, text=True, timeout=180,
                           env=_tool_env())
        if r.returncode != 0 and not (r.stderr or r.stdout).strip():
            # empty-stderr failure = environment flake (load/contention); retry once
            r = subprocess.run([rustc, "--test", "solution_test.rs", "-o", exe],
                               cwd=tmp, capture_output=True, text=True, timeout=180,
                               env=_tool_env())
        if r.returncode != 0:
            return False, f"rustc compile failed rc={r.returncode}: {(r.stderr or r.stdout).strip()[-400:]}", code
        r2 = subprocess.run([exe, "--test"], cwd=tmp,
                            capture_output=True, text=True, timeout=60)
        out = (r2.stdout + r2.stderr).strip()
        return r2.returncode == 0, f"rust test exit={r2.returncode}", out[-2000:]
    except subprocess.TimeoutExpired:
        return False, "rust test timeout", ""


def v_cpp_test(text, function, cpp_test_src):
    code = _extract_code_block(text, ["cpp", "c++"])
    if code is None or function not in code:
        return False, f"no C++ code with {function} found", ""
    tmp = tempfile.mkdtemp(prefix="rme_cpp_")
    try:
        with open(os.path.join(tmp, "solution.hpp"), "w") as f:
            f.write("#include <string>\n#include <vector>\n#include <algorithm>\n"
                    "#include <cmath>\n#include <climits>\nusing namespace std;\n" + code)
        with open(os.path.join(tmp, "main.cpp"), "w") as f:
            f.write(cpp_test_src)
        gpp = _find_tool("g++", "C:/msys64/ucrt64/bin/g++.exe")
        exe = os.path.join(tmp, "sol_test.exe")
        r = subprocess.run([gpp, "-std=c++17", "-O0", "main.cpp", "-o", exe],
                           cwd=tmp, capture_output=True, text=True, timeout=180,
                           env=_tool_env())
        if r.returncode != 0 and not (r.stderr or r.stdout).strip():
            # empty-stderr failure = environment flake (load/contention); retry once
            r = subprocess.run([gpp, "-std=c++17", "-O0", "main.cpp", "-o", exe],
                               cwd=tmp, capture_output=True, text=True, timeout=180,
                               env=_tool_env())
        if r.returncode != 0:
            return False, f"g++ compile failed rc={r.returncode}: {(r.stderr or r.stdout).strip()[-400:]}", code
        r2 = subprocess.run([exe], cwd=tmp, capture_output=True,
                            text=True, timeout=60, env=_tool_env())
        out = (r2.stdout + r2.stderr).strip()
        if r2.returncode != 0 and not out:
            # silent non-zero exit under load (e.g. 0xC0000022 DLL-load flake);
            # a genuine assert failure prints a message — retry once, silently
            r2 = subprocess.run([exe], cwd=tmp, capture_output=True,
                                text=True, timeout=60, env=_tool_env())
            out = (r2.stdout + r2.stderr).strip()
        return r2.returncode == 0, f"cpp test exit={r2.returncode}", out[-2000:]
    except subprocess.TimeoutExpired:
        return False, "cpp test timeout", ""


def score(q, text):
    v = q["verifier"]
    kind = v["kind"]
    if kind == "number":
        ok, detail = v_number(text, v["expected"], v.get("tolerance", 0.5))
        return ok, detail, ""
    if kind == "true_false":
        ok, detail = v_true_false(text, v["expected"])
        return ok, detail, ""
    if kind == "go_test":
        ok, detail, raw = v_go_test(text, v["function"], v.get("go_test") or v["go_test_src"])
        return ok, detail, raw
    if kind == "rust_test":
        ok, detail, raw = v_rust_test(text, v["function"], v["rust_test_src"])
        return ok, detail, raw
    if kind == "cpp_test":
        ok, detail, raw = v_cpp_test(text, v["function"], v["cpp_test_src"])
        return ok, detail, raw
    if kind == "exact_contains":
        ok, d = v_exact_contains(text, v["expected"]); return ok, d, ""
    if kind == "word_count":
        ok, d = v_word_count(text, v["words"], v.get("no_punctuation", True)); return ok, d, ""
    if kind == "markdown_table":
        ok, d = v_markdown_table(text, v["columns"], v["data_rows"]); return ok, d, ""
    if kind == "csv":
        ok, d = v_csv(text, v["header"], v["rows"]); return ok, d, ""
    if kind in ("two_line", "exact_lines"):
        ok, d = v_two_line(text, v["lines"]); return ok, d, ""
    if kind == "json_schema":
        ok, detail, raw = v_json_schema(text, v["keys"], v.get("exact_keys", False),
                                        v.get("ranges"), v.get("enums"))
        return ok, detail, raw
    raise ValueError(f"unknown verifier kind {kind}")


# ------------------------------------------------------------- gguf edit ----
def make_expert_transplant_payload(src_expert, dst_expert, out_path,
                                   layer=0, tensor="ffn_gate_exps", alpha=1.0):
    """Byte-level row transplant: copy hidden-dim row src_expert's quantized
    block bytes over row dst_expert in the target tensor. `tensor` may be a
    short name ("ffn_gate_exps", combined with layer) or a full tensor name
    ("blk.3.attn_q.weight"). Original GGUF is never modified (read-only
    source; payload written to out_path).

    alpha != 1.0 enables quantization-aware MIX mode instead of a full copy:
      F32  : new = (1-a)*dst + a*src per element (exact float arithmetic)
      Q8_0 : dequantize both rows (per-32 scale), mix in float domain,
             requantize with DST scale, clamp q to [-127,127]
      IQ4_XS: not supported for mixing (4.25-bit packed); alpha must be 1.0
    This gives graded, reversible perturbation amplitude per directive 22940."""
    import struct
    sys.path.insert(0, GGUF_PY)
    from gguf import GGUFReader  # noqa
    if tensor.startswith("blk."):
        tname = tensor
    else:
        tname = f"blk.{layer}.{tensor}.weight"
    reader = GGUFReader(MODEL)
    tensor_obj = None
    for t in reader.tensors:
        if t.name == tname:
            tensor_obj = t
            break
    if tensor_obj is None:
        raise KeyError(tname)
    raw = bytes(tensor_obj.data.tobytes())
    import numpy as np
    shape = tensor_obj.shape
    tt = getattr(tensor_obj, "tensor_type", None)
    ttype = getattr(tt, "name", None)
    if ttype is None:
        try:
            from gguf.quants import GGMLQuantizationType
            ttype = GGMLQuantizationType(int(tt)).name
        except Exception:
            ttype = str(tt)
    # TRUE LAYOUT (verified vs driver create_tensor {n_embd_, n_ff_, n_expert_}
    # and ggml-common.h block_iq4_xs static_assert == 136B for QK_K=256):
    #   stored shape [2048, 512, 256] = [n_embd, n_ff, n_expert]
    #   IQ4_XS blocks (136 B) run along the LAST dim (256 experts per block),
    #   so ONE expert is strided, NOT contiguous. A contiguous byte slice of
    #   69632 B = 512 blocks = ONE ROW of n_embd across ALL 256 experts.
    #   The --src/--dst args are therefore ROW-slice indices (honest label:
    #   row transplant, not single-expert transplant).
    n_experts = int(shape[-1])          # 256 (last dim = expert dim)
    n_rows = int(shape[0])              # 2048
    row_bytes = len(raw) // n_rows      # 69632 = one n_embd row, all experts
    assert len(raw) % n_rows == 0, "tensor not evenly divisible by rows"
    assert src_expert < n_rows and dst_expert < n_rows, "row index out of range"
    new = bytearray(raw)
    src = raw[src_expert * row_bytes:(src_expert + 1) * row_bytes]
    assert len(src) == row_bytes
    dst_row = raw[dst_expert * row_bytes:(dst_expert + 1) * row_bytes]
    mix_mode = None
    if alpha != 1.0:
        if "F32" in ttype:
            nf = row_bytes // 4
            assert nf * 4 == row_bytes, "F32 row not 4-byte aligned"
            src_f = struct.unpack(f"<{nf}f", src)
            dst_f = struct.unpack(f"<{nf}f", dst_row)
            mixed = tuple((1.0 - alpha) * d + alpha * s for d, s in zip(dst_f, src_f))
            new_row = struct.pack(f"<{nf}f", *mixed)
            mix_mode = f"F32 linear mix alpha={alpha}"
        elif "Q8_0" in ttype:
            n_blocks = row_bytes // 34
            assert n_blocks * 34 == row_bytes, "Q8_0 row not 34B-block aligned"
            out_blocks = bytearray()
            for b in range(n_blocks):
                sb = src[b * 34:(b + 1) * 34]
                db = dst_row[b * 34:(b + 1) * 34]
                s_scale = struct.unpack("<e", sb[:2])[0]
                d_scale = struct.unpack("<e", db[:2])[0]
                s_q = struct.unpack("<32b", sb[2:34])
                d_q = struct.unpack("<32b", db[2:34])
                new_q = []
                for sq, dq in zip(s_q, d_q):
                    v = (1.0 - alpha) * (dq * d_scale) + alpha * (sq * s_scale)
                    q = int(round(v / d_scale)) if d_scale != 0 else 0
                    new_q.append(max(-127, min(127, q)))
                out_blocks += struct.pack("<e", d_scale) + struct.pack("<32b", *new_q)
            new_row = bytes(out_blocks)
            mix_mode = f"Q8_0 dequant-mix-requant (dst scale kept) alpha={alpha}"
        else:
            raise ValueError(f"alpha mixing unsupported for {ttype}; use alpha=1.0 row transplant")
        new[dst_expert * row_bytes:(dst_expert + 1) * row_bytes] = new_row
    else:
        new[dst_expert * row_bytes:(dst_expert + 1) * row_bytes] = src
    with open(out_path, "wb") as f:
        f.write(bytes(new))
    if len(shape) == 3:
        semantics = ("contiguous row of n_embd across all experts (IQ4_XS blocks "
                     "136B along expert dim; single expert is strided, not "
                     "byte-contiguous)")
    else:
        semantics = (f"contiguous row of n_embd ({n_rows}) across full output dim "
                     f"({n_experts}); quantized blocks contiguous along last dim")
    return {
        "tensor": tname, "shape": [int(x) for x in shape],
        "tensor_type": ttype, "alpha": float(alpha),
        "mix_mode": mix_mode or ("full row copy" if alpha == 1.0 else None),
        "n_experts": n_experts, "n_rows": n_rows,
        "slice_bytes": int(row_bytes), "total_bytes": int(len(raw)),
        "slice_semantics": semantics,
        "src_row": src_expert, "dst_row": dst_expert,
        "src_sha256": hashlib.sha256(src).hexdigest(),
        "orig_dst_sha256": hashlib.sha256(raw[dst_expert * row_bytes:(dst_expert + 1) * row_bytes]).hexdigest(),
        "payload_sha256": hashlib.sha256(bytes(new)).hexdigest(),
        "payload_path": out_path,
    }


# ------------------------------------------------------------------ main ----
def run_questions(session, questions, phase, out_dir):
    results = []
    for q in questions:
        t0 = time.time()
        try:
            resp = session.infer(q["prompt"], q["n_predict"], f"rme-{phase}-{q['id']}")
        except Exception as e:
            results.append({"id": q["id"], "category": q["category"], "error": str(e),
                            "phase": phase})
            continue
        text = "".join(resp.get("pieces", []))
        ok, detail, raw = score(q, text)
        rec = {
            "id": q["id"], "category": q["category"], "split": q.get("split", "dev"),
            "phase": phase,
            "prompt": q["prompt"], "response": text,
            "verifier_detail": detail, "score": ok,
            "verifier_raw": raw,
            "n_prompt_tokens": resp.get("n_prompt_tokens") or len(resp.get("prompt_tokens", [])),
            "n_generated": resp.get("n_generated"),
            "fingerprint": resp.get("fingerprint"),
            "ms_per_token": resp.get("ms_per_token"),
            "tokens": resp.get("tokens"),
            "logits_nan": sum(1 for s in resp.get("steps", []) if s.get("logits_nan", 0) > 0),
            "logits_inf": sum(1 for s in resp.get("steps", []) if s.get("logits_inf", 0) > 0),
            "wall_s": time.time() - t0,
        }
        results.append(rec)
        print(f"[{phase}] {q['id']} score={ok} detail={detail[:120]} "
              f"gen={rec.get('n_generated')} fp={str(rec.get('fingerprint'))[:12]} "
              f"({rec['wall_s']:.0f}s)", flush=True)
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["baseline", "edit", "rollback"])
    ap.add_argument("--questions", default="questions_pilot.json",
                    help="questions JSON file (default questions_pilot.json)")
    ap.add_argument("--baseline", default="results/baseline.json",
                    help="baseline results file for rollback comparison")
    ap.add_argument("--out", default=None)
    ap.add_argument("--tensor", default="blk.0.ffn_gate_exps.weight")
    ap.add_argument("--src", type=int, default=199)
    ap.add_argument("--dst", type=int, default=7)
    ap.add_argument("--layer", type=int, default=0)
    ap.add_argument("--alpha", type=float, default=1.0,
                    help="mix amplitude for quantization-aware perturbation "
                         "(1.0 = full row transplant; F32/Q8_0 only)")
    ap.add_argument("--skip-post-apply", action="store_true",
                    help="rollback phase: skip the post-apply re-run; apply -> "
                         "memory.clear -> run -> compare baseline (fast residue check)")
    args = ap.parse_args()

    qpath = args.questions if os.path.isabs(args.questions) else os.path.join(HERE, args.questions)
    with open(qpath) as f:
        questions = json.load(f)

    out_dir = os.path.join(HERE, "results")
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(os.path.join(HERE, "payloads"), exist_ok=True)
    out_path = args.out or os.path.join(out_dir, f"{args.phase}.json")

    meta = {
        "phase": args.phase, "seed": SEED, "temperature": TEMPERATURE,
        "driver": DRIVER, "model": MODEL, "ctx": CTX, "threads": THREADS, "ngpu": NGPU,
        "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }

    session = DriverSession()
    meta["build_hash"] = session.ready.get("build_hash")
    meta["load_s"] = session.load_s
    print(f"driver ready in {session.load_s:.1f}s build={meta['build_hash']}", flush=True)

    edit_info = None
    if args.phase in ("edit", "rollback"):
        slug = args.tensor.replace("blk.", "").replace(".weight", "").replace(".", "_")
        aslug = f"_a{args.alpha:g}" if args.alpha != 1.0 else ""
        payload_path = os.path.join(HERE, "payloads",
                                    f"rt{args.src}_to_{args.dst}_{slug}{aslug}.bin")
        edit_info = make_expert_transplant_payload(args.src, args.dst, payload_path,
                                                   layer=args.layer,
                                                   tensor=args.tensor,
                                                   alpha=args.alpha)
        print("edit payload: " + json.dumps({k: v for k, v in edit_info.items()
                                             if k != "payload_path"}), flush=True)
        ap_resp = session.send({"op": "weights.apply_full", "tensor": args.tensor,
                                "file": payload_path, "request_id": "rme-apply"})
        meta["apply_full_response"] = ap_resp
        print("apply_full: " + json.dumps(ap_resp)[:400], flush=True)
        if not ap_resp.get("ok", False):
            meta["error"] = "apply_full failed"
            session.close()
            with open(out_path, "w") as f:
                json.dump({"meta": meta, "results": []}, f, indent=1)
            return

    if args.phase == "rollback":
        # TRUE closed loop: edit applied above -> run -> memory.clear (releases
        # COW private copies, restores original GGUF data) -> re-run -> compare
        # post-clear fingerprints/responses against baseline.
        # --skip-post-apply: fast residue check (apply -> clear -> run -> compare).
        if args.skip_post_apply:
            results_post_apply = []
            meta["post_apply_skipped"] = True
        else:
            results_post_apply = run_questions(session, questions, "rollback_post_apply", out_dir)
        clr = session.send({"op": "memory.clear", "request_id": "rme-clear"})
        meta["memory_clear_response"] = clr
        print("memory.clear: " + json.dumps(clr)[:300], flush=True)
        results = run_questions(session, questions, "rollback_post_clear", out_dir)
        base_path = args.baseline if os.path.isabs(args.baseline) else os.path.join(HERE, args.baseline)
        if os.path.exists(base_path):
            with open(base_path) as f:
                base = {r["id"]: r for r in json.load(f)["results"]}
            for r in results:
                b = base.get(r["id"])
                if b:
                    r["fingerprint_matches_baseline"] = (r.get("fingerprint") == b.get("fingerprint"))
                    r["response_matches_baseline"] = (r.get("response") == b.get("response"))
        meta["results_post_apply"] = results_post_apply
        n_match = sum(1 for r in results if r.get("fingerprint_matches_baseline"))
        meta["summary_rollback"] = {
            "n": len(results),
            "fingerprint_matches_baseline": n_match,
            "all_restored": n_match == len(results) and len(results) > 0,
        }
        print(f"ROLLBACK: {n_match}/{len(results)} fingerprints match baseline -> {out_path}",
              flush=True)
        with open(out_path, "w") as f:
            json.dump({"meta": meta, "edit": edit_info, "results": results}, f, indent=1)
        session.close()
        return

    results = run_questions(session, questions, args.phase, out_dir)

    if args.phase == "rollback":
        # verify bit-exact restoration vs baseline
        base_path = os.path.join(out_dir, "baseline.json")
        if os.path.exists(base_path):
            with open(base_path) as f:
                base = {r["id"]: r for r in json.load(f)["results"]}
            for r in results:
                b = base.get(r["id"])
                if b:
                    r["fingerprint_matches_baseline"] = (r.get("fingerprint") == b.get("fingerprint"))
                    r["response_matches_baseline"] = (r.get("response") == b.get("response"))

    summary = {
        "n": len(results),
        "correct": sum(1 for r in results if r.get("score")),
        "per_category": {},
        "per_split": {},
    }
    cats = sorted({r["category"] for r in results})
    for c in cats:
        cr = [r for r in results if r["category"] == c]
        summary["per_category"][c] = {
            "n": len(cr), "correct": sum(1 for r in cr if r.get("score"))}
    splits = sorted({r.get("split", "dev") for r in results})
    for s in splits:
        sr = [r for r in results if r.get("split", "dev") == s]
        summary["per_split"][s] = {
            "n": len(sr), "correct": sum(1 for r in sr if r.get("score")),
            "per_category": {c: {"n": sum(1 for r in sr if r["category"] == c),
                                  "correct": sum(1 for r in sr if r["category"] == c and r.get("score"))}
                             for c in cats}}

    meta["summary"] = summary
    with open(out_path, "w") as f:
        json.dump({"meta": meta, "edit": edit_info, "results": results}, f, indent=1)
    print(f"\nSUMMARY {args.phase}: {summary['correct']}/{summary['n']} correct -> {out_path}",
          flush=True)
    session.close()


if __name__ == "__main__":
    main()
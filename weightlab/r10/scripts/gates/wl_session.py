"""wl_session.py — JSONL session helper for R10 L1 gate runs (wl-driver).

Launches a wl-driver.exe process, waits for its `ready` line, then exchanges
JSONL requests/responses. Every run logs each request/response pair to a raw
JSONL file so the evidence bundle can cite it (G-R-3 convention).
"""
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

DRIVER_CPU = "D:/AI-llama-cpp/llama-wl-r10-driver/build-r10/bin/wl-driver.exe"
DRIVER_CUDA = "D:/AI-llama-cpp/llama-wl-r10-driver/build-r10-cuda/bin/wl-driver.exe"
TOY_GGUF = "D:/AI-llama-cpp/wsl-r10/weightlab/data/toy-qwen4exp/toy.gguf"
REAL_GGUF = "D:/GGUF/Qwen4-35B-A3B-UD-IQ4_XS/Qwen4-35B-A3B-abliterated-UD-IQ4_XS-00001-of-00002.gguf"


class WlSession:
    def __init__(self, driver, model, extra_args=None, log_path=None,
                 ctx=None, threads=None, timeout_s=600):
        self.args = [driver, "--model", model]
        if ctx is not None:
            self.args += ["--ctx", str(ctx)]
        if threads is not None:
            self.args += ["--threads", str(threads)]
        if extra_args:
            self.args += list(extra_args)
        self.log_path = Path(log_path) if log_path else None
        self._log_f = None
        if self.log_path:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            self._log_f = open(self.log_path, "a", encoding="utf-8")
        self.proc = subprocess.Popen(
            self.args,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
        )
        self.timeout_s = timeout_s
        self.ready = None
        self._ready_event = threading.Event()
        self._stderr_lines = []
        threading.Thread(target=self._drain_stderr, daemon=True).start()
        # first stdout line is the ready event
        line = self._readline()
        self.ready = json.loads(line)
        self._log({"_event": "ready", "ready": self.ready})
        if not self.ready.get("ok", True):
            raise RuntimeError(f"driver ready failed: {self.ready}")

    def _drain_stderr(self):
        try:
            for raw in self.proc.stderr:
                s = raw.decode("utf-8", "replace").rstrip("\n")
                self._stderr_lines.append(s)
        except Exception:
            pass

    def _readline(self):
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError(
                "driver closed stdout; stderr tail: "
                + " | ".join(self._stderr_lines[-15:])
            )
        return line

    def send(self, obj, expect_response=True):
        """Send one JSON object; return the response dict (or None)."""
        t0 = time.time()
        self.proc.stdin.write((json.dumps(obj) + "\n").encode("utf-8"))
        self.proc.stdin.flush()
        self._log({"_event": "request", "t": t0, "request": obj})
        if not expect_response:
            return None
        line = self._readline()
        resp = json.loads(line)
        self._log({"_event": "response", "t": time.time(),
                   "elapsed_s": round(time.time() - t0, 3), "response": resp})
        return resp

    def op(self, op, **fields):
        req = {"op": op}
        req.update(fields)
        return self.send(req)

    def quit(self):
        try:
            self.send({"op": "quit"}, expect_response=False)
        except Exception:
            pass
        try:
            self.proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            self.proc.kill()
        return self.proc.returncode

    def kill(self):
        self.proc.kill()
        self.proc.wait(timeout=15)
        return self.proc.returncode

    def _log(self, rec):
        if self._log_f:
            self._log_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            self._log_f.flush()

    def stderr_tail(self, n=20):
        return self._stderr_lines[-n:]


def sha256_file(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
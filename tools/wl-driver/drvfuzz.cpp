// drvfuzz.cpp — R10 G-A1-1: random valid+invalid JSONL op fuzzer for wl-driver.
//
// Spawns wl-driver.exe (JSONL stdin/stdout), drives N random ops mixing valid
// and invalid requests, and asserts the gate contract:
//   * crashes == 0 — the driver survives every op, including malformed lines;
//   * every op expected to fail returns {ok:false, error:<string>};
//   * every op expected to succeed returns {ok:true};
//   * the final `quit` op is acknowledged and the process exits cleanly.
//
// Usage:
//   drvfuzz --driver <wl-driver.exe> --model <path.gguf>
//           [--profile cpu-safe|extra-whole] [--ops 10000] [--seed 1]
//           [--transcript <path>] [--stderr-log <path>] [--dump <caps.json>]
//           [--mmap] [--gpu-layers N] [--ctx N] [--threads N] [--max-applyfull-mib 256]
//           [--infer-fraction 0.05] [--tmpdir <dir>] [--verbose]
//
// Exit codes: 0 = PASS (0 crashes, 0 violations), 1 = FAIL, 2 = usage/startup.
// The verdict must be cited from this process's own exit code + summary line.

#include <nlohmann/json.hpp>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <string>
#include <vector>
#include <random>
#include <fstream>
#include <iostream>
#include <algorithm>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <unistd.h>
#include <signal.h>
#include <fcntl.h>
#include <sys/wait.h>
#endif

using json = nlohmann::json;

// ------------------------------------------------------------------ sha256 --
namespace {

struct Sha256 {
    uint32_t h[8];
    uint64_t len = 0;
    uint8_t  buf[64];
    size_t   bufn = 0;
    static const uint32_t K[64];
    static uint32_t ror(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }
    void init() {
        h[0]=0x6a09e667; h[1]=0xbb67ae85; h[2]=0x3c6ef372; h[3]=0xa54ff53a;
        h[4]=0x510e527f; h[5]=0x9b05688c; h[6]=0x1f83d9ab; h[7]=0x5be0cd19;
        len = 0; bufn = 0;
    }
    void block(const uint8_t * p) {
        uint32_t w[64];
        for (int i = 0; i < 16; i++)
            w[i] = (uint32_t(p[4*i]) << 24) | (uint32_t(p[4*i+1]) << 16) |
                   (uint32_t(p[4*i+2]) << 8) | uint32_t(p[4*i+3]);
        for (int i = 16; i < 64; i++) {
            uint32_t s0 = ror(w[i-15],7) ^ ror(w[i-15],18) ^ (w[i-15] >> 3);
            uint32_t s1 = ror(w[i-2],17) ^ ror(w[i-2],19) ^ (w[i-2] >> 10);
            w[i] = w[i-16] + s0 + w[i-7] + s1;
        }
        uint32_t a=h[0],b=h[1],c=h[2],d=h[3],e=h[4],f=h[5],g=h[6],hh=h[7];
        for (int i = 0; i < 64; i++) {
            uint32_t S1 = ror(e,6) ^ ror(e,11) ^ ror(e,25);
            uint32_t ch = (e & f) ^ (~e & g);
            uint32_t t1 = hh + S1 + ch + K[i] + w[i];
            uint32_t S0 = ror(a,2) ^ ror(a,13) ^ ror(a,22);
            uint32_t mj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t t2 = S0 + mj;
            hh=g; g=f; f=e; e=d+t1; d=c; c=b; b=a; a=t1+t2;
        }
        h[0]+=a; h[1]+=b; h[2]+=c; h[3]+=d; h[4]+=e; h[5]+=f; h[6]+=g; h[7]+=hh;
    }
    void update(const uint8_t * p, size_t n) {
        len += n;
        while (n) {
            size_t k = std::min(n, 64 - bufn);
            memcpy(buf + bufn, p, k); bufn += k; p += k; n -= k;
            if (bufn == 64) { block(buf); bufn = 0; }
        }
    }
    std::string hex() {
        uint8_t tail[128];
        uint64_t bits = len * 8;
        memcpy(tail, buf, bufn);
        tail[bufn++] = 0x80;
        while (bufn % 64 != 56) tail[bufn++] = 0;
        for (int i = 7; i >= 0; i--) tail[bufn++] = uint8_t(bits >> (8*i));
        for (size_t off = 0; off < bufn; off += 64) block(tail + off);
        static const char * hx = "0123456789abcdef";
        std::string s;
        for (int i = 0; i < 8; i++)
            for (int sh = 28; sh >= 0; sh -= 4) s += hx[(h[i] >> sh) & 15];
        return s;
    }
};
const uint32_t Sha256::K[64] = {
    0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
    0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
    0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
    0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
    0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
    0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
    0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
    0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2};
} // namespace

static std::string sha256_hex(const uint8_t * p, size_t n) {
    Sha256 s; s.init(); s.update(p, n); return s.hex();
}
static std::string sha256_hex(const std::string & s) {
    return sha256_hex(reinterpret_cast<const uint8_t *>(s.data()), s.size());
}

// ------------------------------------------------------------ small helpers --
static bool write_file_bytes(const std::string & path, const std::vector<uint8_t> & b) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) return false;
    if (!b.empty()) f.write(reinterpret_cast<const char *>(b.data()), std::streamsize(b.size()));
    return bool(f);
}

// Build a WLX1 blob: magic | u32 count | per extent {u16 namelen, name,
// u64 mem_offset, u32 size, base_sha[32], new_sha[32], data}.
// R10 G-A1-1 fix: extents carry raw data pointers instead of json arrays.
// Materializing a 417 MB tensor as json::array (16 B/element + vector-growth
// peaks) needed ~7-10 GB inside the fuzzer and threw std::bad_alloc on the
// 32 GB machine while the driver held the real model -- the deterministic
// G-A1-1 cpu-safe crash at the first pair op on output.weight. Raw spans keep
// peak memory at ~1.2x the payload; the WLX1 wire format is unchanged.
struct WlxExtent {
    std::string name;
    uint64_t mem_offset = 0;
    uint64_t size = 0;
    std::string base_sha;
    std::string new_sha;
    const uint8_t * data = nullptr;
    size_t data_len = 0;
};
static std::vector<uint8_t> build_wlx(const std::vector<WlxExtent> & extents) {
    auto put_u = [](std::vector<uint8_t> & o, uint64_t v, int n) {
        for (int i = 0; i < n; i++) o.push_back(uint8_t(v >> (8 * i)));
    };
    std::vector<uint8_t> out;
    out.insert(out.end(), {'W','L','X','1'});
    put_u(out, extents.size(), 4);
    for (const auto & e : extents) {
        put_u(out, e.name.size(), 2);
        out.insert(out.end(), e.name.begin(), e.name.end());
        put_u(out, e.mem_offset, 8);
        put_u(out, e.size, 4);
        const std::string & bs = e.base_sha;
        const std::string & ns = e.new_sha;
        if (bs.size() != 64 || ns.size() != 64) {
            fprintf(stderr, "drvfuzz: build_wlx BAD-SHA name=%s bs_len=%zu ns_len=%zu data_len=%zu\n",
                    e.name.c_str(), bs.size(), ns.size(), e.data_len);
        }
        for (int i = 0; i < 32; i++) {
            auto hv = [](const std::string & s, int k) {
                unsigned v = 0; std::sscanf(s.substr(2*k, 2).c_str(), "%02x", &v); return uint8_t(v);
            };
            out.push_back(hv(bs, i));
        }
        for (int i = 0; i < 32; i++) {
            auto hv = [](const std::string & s, int k) {
                unsigned v = 0; std::sscanf(s.substr(2*k, 2).c_str(), "%02x", &v); return uint8_t(v);
            };
            out.push_back(hv(ns, i));
        }
        if (e.data && e.data_len) out.insert(out.end(), e.data, e.data + e.data_len);
    }
    return out;
}

// ------------------------------------------------------------- driver proc --
struct DriverProc {
#ifdef _WIN32
    HANDLE h_in_w = INVALID_HANDLE_VALUE;   // driver stdin  (we write)
    HANDLE h_out_r = INVALID_HANDLE_VALUE; // driver stdout (we read)
    HANDLE h_proc = INVALID_HANDLE_VALUE;
#else
    int pid = -1;
    int fd_in = -1;   // write end
    int fd_out = -1;  // read end
#endif
    bool alive = false;

    bool start(const std::string & driver, const std::vector<std::string> & arglist, const std::string & stderr_log) {
#ifdef _WIN32
        SECURITY_ATTRIBUTES sa; sa.nLength = sizeof(sa); sa.lpSecurityDescriptor = nullptr; sa.bInheritHandle = TRUE;
        HANDLE pin_r = nullptr, pin_w = nullptr, pout_r = nullptr, pout_w = nullptr;
        if (!CreatePipe(&pin_r, &pin_w, &sa, 0)) return false;
        if (!CreatePipe(&pout_r, &pout_w, &sa, 0)) return false;
        // R10 G-A1-1 fix: clear inherit on the PARENT-side pipe ends only.
        // The child receives pin_r (its stdin) and pout_w (its stdout) via
        // STARTUPINFO — those two MUST stay inheritable; pin_w (parent writes
        // requests) and pout_r (parent reads responses) must not leak in.
        // Previously this was backwards: the child's stdin handle was invalid,
        // std::getline failed on the first read, and the driver exited 0
        // silently before emitting READY ("driver died before ready event").
        SetHandleInformation(pin_w, HANDLE_FLAG_INHERIT, 0);
        SetHandleInformation(pout_r, HANDLE_FLAG_INHERIT, 0);
        HANDLE h_err = INVALID_HANDLE_VALUE;
        if (!stderr_log.empty())
            h_err = CreateFileA(stderr_log.c_str(), GENERIC_WRITE, FILE_SHARE_READ, nullptr,
                                CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
        STARTUPINFOA si; ZeroMemory(&si, sizeof(si)); si.cb = sizeof(si);
        si.dwFlags = STARTF_USESTDHANDLES;
        si.hStdInput  = pin_r;
        si.hStdOutput = pout_w;
        si.hStdError  = (h_err != INVALID_HANDLE_VALUE) ? h_err : GetStdHandle(STD_ERROR_HANDLE);
        PROCESS_INFORMATION pi;
        std::string cmd = "\"" + driver + "\"";
        for (const auto & a : arglist) cmd += " \"" + a + "\"";
        if (!CreateProcessA(nullptr, cmd.data(), nullptr, nullptr, TRUE, CREATE_NO_WINDOW,
                            nullptr, nullptr, &si, &pi)) {
            if (h_err != INVALID_HANDLE_VALUE) CloseHandle(h_err);
            return false;
        }
        CloseHandle(pin_r); CloseHandle(pout_w); CloseHandle(pi.hThread);
        h_in_w = pin_w; h_out_r = pout_r; h_proc = pi.hProcess;
        if (h_err != INVALID_HANDLE_VALUE) CloseHandle(h_err);
        alive = true;
        return true;
#else
        int in_pipe[2], out_pipe[2];
        if (pipe(in_pipe) || pipe(out_pipe)) return false;
        pid = fork();
        if (pid < 0) return false;
        if (pid == 0) {
            dup2(in_pipe[0], STDIN_FILENO);
            dup2(out_pipe[1], STDOUT_FILENO);
            if (!stderr_log.empty()) {
                int fd = open(stderr_log.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
                if (fd >= 0) dup2(fd, STDERR_FILENO);
            }
            close(in_pipe[0]); close(in_pipe[1]); close(out_pipe[0]); close(out_pipe[1]);
            std::vector<const char *> cv;
            cv.push_back(driver.c_str());
            for (const auto & a : arglist) cv.push_back(a.c_str());
            cv.push_back(nullptr);
            execv(driver.c_str(), cv.data());
            _exit(127);
        }
        close(in_pipe[0]); close(out_pipe[1]);
        fd_in = in_pipe[1]; fd_out = out_pipe[0];
        alive = true;
        return true;
#endif
    }

    bool write_line(const std::string & line) {
        std::string full = line + "\n";
#ifdef _WIN32
        DWORD off = 0;
        return WriteFile(h_in_w, full.data(), DWORD(full.size()), &off, nullptr) && off == full.size();
#else
        size_t off = 0;
        while (off < full.size()) {
            ssize_t n = write(fd_in, full.data() + off, full.size() - off);
            if (n <= 0) return false;
            off += size_t(n);
        }
        return true;
#endif
    }

    // Read one '\n'-terminated line. Returns true on line, false on EOF/error.
    bool read_line(std::string & out) {
        out.clear();
#ifdef _WIN32
        for (;;) {
            char c; DWORD n = 0;
            if (!ReadFile(h_out_r, &c, 1, &n, nullptr) || n == 0) return !out.empty();
            if (c == '\n') return true;
            out.push_back(c);
            if (out.size() > (64u << 20)) return true; // oversized line guard
        }
#else
        for (;;) {
            char c; ssize_t n = read(fd_out, &c, 1);
            if (n == 0) return !out.empty();
            if (n < 0) return !out.empty();
            if (c == '\n') return true;
            out.push_back(c);
            if (out.size() > (64u << 20)) return true;
        }
#endif
    }

    int wait_exit(int timeout_ms) {
#ifdef _WIN32
        DWORD r = WaitForSingleObject(h_proc, DWORD(timeout_ms));
        if (r == WAIT_OBJECT_0) {
            DWORD code = 0; GetExitCodeProcess(h_proc, &code); return int(code);
        }
        return -1;
#else
        int status = 0;
        pid_t r;
        int spins = 0;
        while ((r = waitpid(pid, &status, WNOHANG)) == 0 && spins++ < timeout_ms / 10) {
            usleep(10000);
        }
        if (r == pid) return WIFEXITED(status) ? WEXITSTATUS(status) : 128 + WTERMSIG(status);
        return -1;
#endif
    }

    void close_all() {
#ifdef _WIN32
        if (h_in_w != INVALID_HANDLE_VALUE) CloseHandle(h_in_w);
        if (h_out_r != INVALID_HANDLE_VALUE) CloseHandle(h_out_r);
        if (h_proc != INVALID_HANDLE_VALUE) {
            TerminateProcess(h_proc, 1);
            WaitForSingleObject(h_proc, 2000);
            CloseHandle(h_proc);
        }
#else
        if (fd_in >= 0) close(fd_in);
        if (fd_out >= 0) close(fd_out);
        if (pid > 0) { kill(pid, SIGKILL); waitpid(pid, nullptr, 0); }
#endif
        alive = false;
    }
};

// ------------------------------------------------------------------- main ---
int main(int argc, char ** argv) {
    std::string driver, model, profile = "cpu-safe", transcript, stderr_log, dump, tmpdir = ".";
    long ops = 10000;
    unsigned seed = 1;
    bool use_mmap = false;
    int gpu_layers = -1;
    long ctx = 0;          // R10: passthrough — real-model native ctx (1M) needs a 20 GiB KV cache
    long threads = 0;      // that small-RAM ODA machines cannot commit; --ctx keeps legs runnable
    long max_applyfull_mib = 256;
    double infer_fraction = 0.05;
    bool verbose = false;

    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto val = [&](void) -> std::string {
            if (i + 1 >= argc) { fprintf(stderr, "drvfuzz: missing value for %s\n", a.c_str()); exit(2); }
            return argv[++i];
        };
        if      (a == "--driver")             driver = val();
        else if (a == "--model")              model = val();
        else if (a == "--profile")            profile = val();
        else if (a == "--ops")                ops = strtol(val().c_str(), nullptr, 10);
        else if (a == "--seed")               seed = uint32_t(strtol(val().c_str(), nullptr, 10));
        else if (a == "--transcript")         transcript = val();
        else if (a == "--stderr-log")         stderr_log = val();
        else if (a == "--dump")               dump = val();
        else if (a == "--tmpdir")             tmpdir = val();
        else if (a == "--gpu-layers")         gpu_layers = atoi(val().c_str());
        else if (a == "--ctx")               ctx = strtol(val().c_str(), nullptr, 10);
        else if (a == "--threads")           threads = strtol(val().c_str(), nullptr, 10);
        else if (a == "--max-applyfull-mib") max_applyfull_mib = strtol(val().c_str(), nullptr, 10);
        else if (a == "--infer-fraction")     infer_fraction = atof(val().c_str());
        else if (a == "--mmap")               use_mmap = true;
        else if (a == "--verbose")            verbose = true;
        else { fprintf(stderr, "drvfuzz: unknown arg %s\n", a.c_str()); return 2; }
    }
    if (driver.empty() || model.empty()) {
        fprintf(stderr, "drvfuzz: --driver and --model are required\n");
        return 2;
    }

    std::mt19937 rng(seed);

    // ---- build driver command line ----
    std::vector<std::string> dargs;
    dargs.push_back("--model"); dargs.push_back(model);
    dargs.push_back("--edit-profile"); dargs.push_back(profile); // R10: driver parses --edit-profile (canonical per WL9-01 remediation)
    if (use_mmap) dargs.push_back("--mmap");
    if (gpu_layers >= 0) { dargs.push_back("--gpu-layers"); dargs.push_back(std::to_string(gpu_layers)); }
    if (ctx > 0) { dargs.push_back("--ctx"); dargs.push_back(std::to_string(ctx)); }
    if (threads > 0) { dargs.push_back("--threads"); dargs.push_back(std::to_string(threads)); }
    // R10: the dump file is consumed locally above (dump_sha lookup); the driver\n    // has no --discovery-dump flag (it would exit 2 on unknown arg before ready).

    DriverProc proc;
    if (!proc.start(driver, dargs, stderr_log)) {
        fprintf(stderr, "drvfuzz: failed to start driver: %s\n", driver.c_str());
        return 2;
    }

    // ---- read the ready event (model load can take minutes) ----
    std::string line;
    if (!proc.read_line(line)) {
        fprintf(stderr, "drvfuzz: driver died before ready event\n");
        proc.close_all();
        return 2;
    }
    json ready;
    try { ready = json::parse(line); } catch (...) {
        fprintf(stderr, "drvfuzz: non-json ready event: %.200s\n", line.c_str());
        proc.close_all();
        return 2;
    }
    if (verbose) fprintf(stderr, "drvfuzz: ready: %s\n", line.substr(0, 200).c_str());
    // R10: the driver emits {"event":"error","error":...} and exits 1 when
    // context init fails (e.g. KV cache larger than RAM); surface that here
    // instead of dying later with a cryptic "no caps response".
    if (ready.value("event", std::string()) != "ready") {
        fprintf(stderr, "drvfuzz: driver did not reach ready state: %.200s\n", line.c_str());
        proc.close_all();
        return 2;
    }

    // ---- caps: tensor pool ----
    auto send = [&](const std::string & l, std::string & resp) -> bool {
        if (!proc.write_line(l)) return false;
        return proc.read_line(resp);
    };
    {
        std::string r;
        if (!send("{\"op\":\"weights.caps\"}", r) || r.empty()) {
            fprintf(stderr, "drvfuzz: no caps response (driver died at startup?)\n");
            proc.close_all();
            return 2;
        }
        json cj;
        try { cj = json::parse(r); } catch (...) {
            fprintf(stderr, "drvfuzz: caps not json: %.200s\n", r.c_str());
            proc.close_all();
            return 2;
        }
        if (!cj.value("ok", false)) {
            fprintf(stderr, "drvfuzz: caps failed: %s\n", cj.dump(0, ' ', 400).c_str());
            proc.close_all();
            return 2;
        }
    }

    // Re-request caps for the pool (deterministic; cheap).
    std::string rcap;
    if (!send("{\"op\":\"weights.caps\"}", rcap)) { proc.close_all(); return 2; }
    json caps = json::parse(rcap);
    struct T { std::string name; long nbytes; std::string dtype; std::string writable; std::string bclass; };
    std::vector<T> pool;
    for (auto & t : caps.value("tensors", json::array())) {
        T x;
        x.name     = t.value("tensor", t.value("name", std::string()));
        x.nbytes   = t.value("nbytes", 0L);
        x.dtype    = t.value("dtype", std::string());
        x.writable = t.value("writable", std::string());
        x.bclass   = t.value("buffer_class", std::string());
        if (!x.name.empty() && x.nbytes > 0) pool.push_back(x);
    }
    if (pool.empty()) {
        fprintf(stderr, "drvfuzz: caps contains no tensors\n");
        proc.close_all();
        return 2;
    }
    std::vector<const T *> pool_he, pool_dev, pool_none, pool_w;
    for (auto & t : pool) {
        if (t.bclass == "HOST_EXTRA") pool_he.push_back(&t);
        else if (t.bclass == "DEVICE") pool_dev.push_back(&t);
        if (t.writable == "none") pool_none.push_back(&t);
        else pool_w.push_back(&t);
    }

    // ---- dump lookup (for base_sha of HOST_EXTRA tensors) ----
    json dumpj;
    bool have_dump = false;
    if (!dump.empty()) {
        std::ifstream f(dump);
        if (f) {
            try { dumpj = json::parse(f); have_dump = true; } catch (...) {}
        }
    }
    auto dump_sha = [&](const std::string & name) -> std::string {
        if (!have_dump) return {};
        for (auto & e : dumpj.value("tensors", json::array()))
            if (e.value("name", std::string()) == name) return e.value("data_sha256", std::string());
        return {};
    };

    // ---- scratch files ----
    // Normalize separators BEFORE any JSON embedding: Windows-native paths
    // ("D:\dir") produce invalid JSON escapes (\A, \l, \g...) -> driver
    // parse_error. Generic form (forward slashes) is JSON-safe and the
    // driver's file opens accept both.
    for (auto & c : tmpdir) if (c == '\\') c = '/';
    std::string wlx_path  = tmpdir + "/drvfuzz_wlx.wlx";
    std::string full_path = tmpdir + "/drvfuzz_full.bin";
    std::ofstream tf;
    if (!transcript.empty()) tf.open(transcript);

    auto rand_bytes = [&](size_t n) {
        std::vector<uint8_t> b(n);
        for (size_t i = 0; i < n; i++) b[i] = uint8_t(rng());
        return b;
    };

    // ---- counters ----
    long n_ops = 0, n_crash = 0, n_viol = 0, n_pass = 0, n_any = 0;
    std::vector<std::string> violations;
    auto record = [&](const std::string & tag, const std::string & expect,
                      const std::string & sent, const std::string & resp, const std::string & verdict) {
        if (tf) tf << json{{"i", n_ops}, {"tag", tag}, {"expect", expect},
                           {"sent", sent}, {"resp", resp.size() > 4096 ? resp.substr(0, 4096) : resp},
                           {"verdict", verdict}}.dump() << std::endl;
    };

    // run one op line; expect: "true"|"false"|"any". Returns verdict string.
    std::string last_live_sha; // sha from the most recent weights.read (for paired apply)
    auto run_op = [&](const std::string & tag, const std::string & expect, const std::string & line) -> bool {
        n_ops++;
        std::string resp;
        if (!send(line, resp)) {
            n_crash++;
            record(tag, expect, line, "<EOF>", "crash");
            if (violations.size() < 50) violations.push_back(tag + ": CRASH/EOF on " + line.substr(0, 160));
            return false;
        }
        json r;
        bool parsed = true;
        try { r = json::parse(resp); } catch (...) { parsed = false; }
        if (!parsed) {
            n_viol++;
            record(tag, expect, line, resp.substr(0, 512), "violation");
            if (violations.size() < 50) violations.push_back(tag + ": non-json response: " + resp.substr(0, 120));
            return false;
        }
        bool ok = r.value("ok", false);
        std::string verdict;
        if (expect == "true")  verdict = ok ? "pass" : "violation";
        else if (expect == "false") verdict = ok ? "violation" : "pass";
        else { verdict = "any"; }
        if (verdict == "violation") {
            n_viol++;
            if (violations.size() < 50)
                violations.push_back(tag + ": expected ok=" + expect + " got " + r.dump(0, ' ', 200));
        } else if (verdict == "pass") n_pass++;
        else n_any++;
        record(tag, expect, line, resp.substr(0, 4096), verdict);
        if (verbose && verdict != "any")
            fprintf(stderr, "drvfuzz: %s %s -> %s\n", tag.c_str(), expect.c_str(), verdict.c_str());
        return true;
    };

    // helper: expect string for a tensor given a write class
    auto expect_for = [&](const T & t, bool write_op) -> std::string {
        if (!write_op) { // read op
            return t.bclass == "HOST_EXTRA" ? "false" : "true";
        }
        if (t.writable == "none") return "false";   // readonly_buffer
        return "true";                               // full or partial (whole-tensor)
    };

    // ---- fuzz loop ----
    // R10 G-A1-1 fix: bad_alloc guard. A failed allocation under memory
    // pressure records the op as a counted violation (skip) instead of
    // terminating the fuzzer with an uncaught std::bad_alloc.
    while (n_ops < ops) {
        try {
        int roll = int(rng() % 100);
        // 35% valid, 45% invalid, 20% edge
        if (roll < 45) {
            // ---------------- INVALID (expect false) ----------------
            int k = int(rng() % 14);
            const T & t = pool.empty() ? pool[0] : pool[rng() % pool.size()];
            std::string line;
            switch (k) {
            case 0:  line = "{\"op\":\"nosuchop\"}"; break;
            case 1:  line = "{}"; break;
            case 2:  line = "{\"op\":\"weights.read\"}"; break;
            case 3:  line = "{\"op\":\"weights.read\",\"extents\":\"nope\"}"; break;
            case 4:  line = "{\"op\":\"weights.read\",\"extents\":[{\"tensor\":\"__nope__\",\"mem_offset\":0,\"size\":16}]}"; break;
            case 5:  line = "{\"op\":\"weights.read\",\"extents\":[{\"tensor\":" + std::to_string(int(rng())) + ",\"mem_offset\":0,\"size\":16}]}"; break;
            case 6:  line = "{\"op\":\"weights.apply\"}"; break;
            case 7:  line = "{\"op\":\"weights.apply\",\"wlx_file\":\"" + tmpdir + "/__nope__.wlx\"}"; break;
            case 8:  line = "{\"op\":\"weights.apply_full\",\"tensor\":\"" + t.name + "\"}"; break;
            case 9:  line = "{\"op\":\"weights.apply_full\",\"tensor\":\"__nope__\",\"file\":\"" + full_path + "\"}"; break;
            case 10: line = "{\"op\":\"weights.apply_full\",\"tensor\":\"" + t.name + "\",\"file\":\"" + tmpdir + "/__nope__.bin\"}"; break;
            case 11: line = "{\"op\":\"hook.set\",\"hook\":\"nope\"}"; break;
            case 12: line = "{\"op\":\"hook.set\",\"hook\":{\"0\":\"nope\"}}"; break;
            default: line = "{\"op\":\"hook.set\",\"hook\":{\"x.y\":{\"0\":{\"bias\":0}}}}"; break;
            }
            run_op("invalid#" + std::to_string(k), "false", line);
        } else if (roll < 90) {
            // ---------------- VALID ----------------
            int k = int(rng() % 100);
            if (k < 6) {
                run_op("valid.caps", "true", "{\"op\":\"weights.caps\"}");
            } else if (k < 14) {
                run_op("valid.status", "true", "{\"op\":\"engine.status\"}");
            } else if (k < 20) {
                run_op("valid.memclear", "true", "{\"op\":\"memory.clear\"}");
            } else if (k < 26) {
                run_op("valid.hookset", "true", "{\"op\":\"hook.set\",\"hook\":{\"0\":{\"3\":{\"bias\":0}}}}");
            } else if (k < 30) {
                run_op("valid.hookset_empty", "true", "{\"op\":\"hook.set\",\"hook\":{}}");
            } else if (k < 40) {
                // read whole tensor
                const T & t = pool[rng() % pool.size()];
                run_op("valid.read_whole", expect_for(t, false),
                       "{\"op\":\"weights.read\",\"extents\":[{\"tensor\":\"" + t.name +
                       "\",\"mem_offset\":0,\"size\":" + std::to_string(t.nbytes) + "}]}");
            } else if (k < 48) {
                // read partial extent
                const T & t = pool[rng() % pool.size()];
                long half = t.nbytes / 2;
                run_op("valid.read_partial", expect_for(t, false),
                       "{\"op\":\"weights.read\",\"extents\":[{\"tensor\":\"" + t.name +
                       "\",\"mem_offset\":0,\"size\":" + std::to_string(half) + "}]}");
            } else if (k < 52) {
                // read zero-size extent (edge: harmless)
                const T & t = pool[rng() % pool.size()];
                run_op("edge.read_zero", "any",
                       "{\"op\":\"weights.read\",\"extents\":[{\"tensor\":\"" + t.name +
                       "\",\"mem_offset\":0,\"size\":0}]}");
            } else if (k < 60) {
                // paired wlx apply: read (get live sha) then apply whole-tensor
                const T & t = pool[rng() % pool.size()];
                std::string rl;
                if (!send("{\"op\":\"weights.read\",\"extents\":[{\"tensor\":\"" + t.name +
                          "\",\"mem_offset\":0,\"size\":" + std::to_string(t.nbytes) + "}]}", rl)) {
                    n_crash++; record("pair.read", "?", "read", "<EOF>", "crash"); continue;
                }
                std::string live;
                try {
                    json rr = json::parse(rl);
                    live = rr.at("per_extent").at(0).value("sha256", std::string());
                } catch (...) {}
                n_ops++;
                bool rok = !live.empty();
                record("pair.read", t.bclass == "HOST_EXTRA" ? "false" : "true", rl, rl.substr(0, 512),
                       t.bclass == "HOST_EXTRA" ? (!rok ? "pass" : "violation") : (rok ? "pass" : "violation"));
                if (t.bclass == "HOST_EXTRA" && rok) n_viol++; // he read should fail
                if (t.bclass == "HOST_EXTRA" && !rok) n_pass++;
                if (!rok) {
                    // he read refused -> use dump sha if we have it
                    live = dump_sha(t.name);
                    if (live.empty()) continue; // cannot build a correct base_sha
                }
                std::vector<uint8_t> data = rand_bytes(size_t(t.nbytes));
                std::string new_sha = sha256_hex(data.data(), data.size());
                WlxExtent ex;
                ex.name = t.name; ex.mem_offset = 0; ex.size = uint64_t(t.nbytes);
                ex.base_sha = live; ex.new_sha = new_sha;
                ex.data = data.data(); ex.data_len = data.size();
                std::vector<uint8_t> wlx = build_wlx({ex});
                if (!write_file_bytes(wlx_path, wlx)) { record("pair.wlxwrite", "any", wlx_path, "<fail>", "any"); continue; }
                std::string expect = (t.writable == "none") ? "false" : "true";
                run_op("pair.apply", expect,
                       "{\"op\":\"weights.apply\",\"wlx_file\":\"" + wlx_path + "\"}");
            } else if (k < 66) {
                // apply_full exact-length random bytes
                std::vector<const T *> cand;
                for (auto & t : pool) if (t.nbytes <= max_applyfull_mib * (1L << 20)) cand.push_back(&t);
                if (cand.empty()) { run_op("valid.status", "true", "{\"op\":\"engine.status\"}"); continue; }
                const T & t = *cand[rng() % cand.size()];
                std::vector<uint8_t> data = rand_bytes(size_t(t.nbytes));
                if (!write_file_bytes(full_path, data)) { record("af.write", "any", full_path, "<fail>", "any"); continue; }
                std::string expect = (t.writable == "none") ? "false" : "true";
                run_op("valid.apply_full", expect,
                       "{\"op\":\"weights.apply_full\",\"tensor\":\"" + t.name + "\",\"file\":\"" + full_path + "\"}");
            } else if (k < 70) {
                // multi-extent wlx apply (two whole tensors)
                std::vector<const T *> cand;
                for (auto & t : pool) if (t.nbytes <= 64L * (1L << 20)) cand.push_back(&t);
                if (cand.size() < 2) { run_op("valid.status", "true", "{\"op\":\"engine.status\"}"); continue; }
                const T & t1 = *cand[rng() % cand.size()];
                const T & t2 = *cand[rng() % cand.size()];
                bool any_none = (t1.writable == "none") || (t2.writable == "none");
                std::vector<WlxExtent> exs;
                std::vector<std::vector<uint8_t>> multi_data; // keep raw payloads alive for the extents
                bool ok_build = true;
                for (const T * tp : {&t1, &t2}) {
                    // live sha: dump when HOST_EXTRA, else weights.read (works for
                    // all readable tensors incl. file_only manifest tensors)
                    std::string live;
                    if (tp->bclass == "HOST_EXTRA") {
                        live = dump_sha(tp->name);
                    } else {
                        std::string rline, rresp;
                        if (send(json({{"op", "weights.read"},
                                {"extents", json::array({{{"tensor", tp->name}, {"mem_offset", 0}, {"size", uint64_t(tp->nbytes)}}})}}).dump(), rresp)) {
                            try { json rs = json::parse(rresp);
                                  if (rs.contains("per_extent") && rs["per_extent"].size() == 1)
                                      live = rs["per_extent"][0].value("sha256", std::string());
                            } catch (...) {}
                        }
                    }
                    if (live.empty()) { ok_build = false; break; }
                    multi_data.push_back(rand_bytes(size_t(tp->nbytes)));
                    WlxExtent ex;
                    ex.name = tp->name; ex.mem_offset = 0; ex.size = uint64_t(tp->nbytes);
                    ex.base_sha = live;
                    ex.new_sha = sha256_hex(multi_data.back().data(), multi_data.back().size());
                    ex.data = multi_data.back().data(); ex.data_len = multi_data.back().size();
                    exs.push_back(ex);
                }
                if (!ok_build) { run_op("valid.status", "true", "{\"op\":\"engine.status\"}"); continue; }
                if (!write_file_bytes(wlx_path, build_wlx(exs))) { record("multi.wlxwrite", "any", wlx_path, "<fail>", "any"); continue; }
                run_op("valid.multi_apply", any_none ? "false" : "true",
                       "{\"op\":\"weights.apply\",\"wlx_file\":\"" + wlx_path + "\"}");
            } else if (k < 76) {
                // engine.infer (fraction-controlled by caller via ops budget)
                if (double(rng() % 1000) / 1000.0 < infer_fraction) {
                    bool rst = (rng() % 2) == 0;
                    run_op("valid.infer", "true",
                           "{\"op\":\"engine.infer\",\"prompt\":\"The capital of France is\",\"n_predict\":1,\"topk\":4,\"reset\":" +
                           std::string(rst ? "true" : "false") + "}");
                } else {
                    run_op("valid.status", "true", "{\"op\":\"engine.status\"}");
                }
            } else if (k < 80) {
                // apply_full with correct base_sha from dump (non-HOST_EXTRA only)
                std::vector<const T *> cand;
                for (auto & t : pool)
                    if (t.bclass != "HOST_EXTRA" && t.nbytes <= max_applyfull_mib * (1L << 20)) cand.push_back(&t);
                if (cand.empty() || !have_dump) { run_op("valid.status", "true", "{\"op\":\"engine.status\"}"); continue; }
                const T & t = *cand[rng() % cand.size()];
                std::string live = dump_sha(t.name);
                if (live.empty()) { run_op("valid.status", "true", "{\"op\":\"engine.status\"}"); continue; }
                std::vector<uint8_t> data = rand_bytes(size_t(t.nbytes));
                if (!write_file_bytes(full_path, data)) { record("afbase.write", "any", full_path, "<fail>", "any"); continue; }
                run_op("edge.apply_full_basesha", "any",
                       "{\"op\":\"weights.apply_full\",\"tensor\":\"" + t.name + "\",\"file\":\"" + full_path +
                       "\",\"base_sha\":\"" + live + "\"}");
            } else if (k < 84) {
                // activation / filtered-name write -> unknown_tensor (G-A1-2).
                // R10 G-A1-1: "ffn_moe_logits-0" is itself a stored tensor on
                // some models (Qwen4-35B-A3B UD: 1024 B), so the probe name
                // must be verified absent from the caps set — fall back to a
                // layer index no model carries.
                std::string probe = "ffn_moe_logits-0";
                auto in_pool = [&](const std::string & n) {
                    for (auto & t : pool) if (t.name == n) return true;
                    return false;
                };
                if (in_pool(probe)) probe = "ffn_moe_logits-999";
                if (in_pool(probe)) probe = "ffn_moe_logits-999-x";
                run_op("edge.unknown_tensor", "false",
                       "{\"op\":\"weights.apply_full\",\"tensor\":\"" + probe + "\",\"file\":\"" + full_path + "\"}");
            } else if (k < 88) {
                // stale generation
                run_op("edge.stale_gen", "false",
                       "{\"op\":\"weights.apply_full\",\"tensor\":\"" + pool[rng() % pool.size()].name +
                       "\",\"file\":\"" + full_path + "\",\"expect_generation\":999999}");
            } else if (k < 92) {
                // lora missing args
                run_op("edge.lora_missing", "false", "{\"op\":\"lora.load\"}");
            } else if (k < 96) {
                // fault-injected apply (needs a wlx; build a tiny one)
                std::vector<const T *> cand;
                for (auto & t : pool) if (t.nbytes <= 16L * (1L << 20)) cand.push_back(&t);
                if (cand.empty()) { run_op("valid.status", "true", "{\"op\":\"engine.status\"}"); continue; }
                const T & t = *cand[rng() % cand.size()];
                std::string live = (t.bclass == "HOST_EXTRA") ? dump_sha(t.name) : std::string(64, '0');
                if (live.empty()) { run_op("valid.status", "true", "{\"op\":\"engine.status\"}"); continue; }
                std::vector<uint8_t> data = rand_bytes(size_t(t.nbytes));
                WlxExtent ex;
                ex.name = t.name; ex.mem_offset = 0; ex.size = uint64_t(t.nbytes);
                ex.base_sha = live;
                ex.new_sha = sha256_hex(data.data(), data.size());
                ex.data = data.data(); ex.data_len = data.size();
                if (!write_file_bytes(wlx_path, build_wlx({ex}))) { record("fault.wlxwrite", "any", wlx_path, "<fail>", "any"); continue; }
                run_op("edge.fault_apply", "false",
                       "{\"op\":\"weights.apply\",\"wlx_file\":\"" + wlx_path + "\",\"fault\":{\"fail_write_at\":0}}");
            } else {
                // infer continuation (reset=false)
                run_op("valid.infer_cont", "any",
                       "{\"op\":\"engine.infer\",\"prompt\":\" of\",\"n_predict\":1,\"topk\":4,\"reset\":false}");
            }
        } else {
            // ---------------- EDGE / malformed lines ----------------
            int k = int(rng() % 10);
            const T & t = pool[rng() % pool.size()];
            std::string line;
            switch (k) {
            case 0:  line = "{\"op\": \"weights.read\", \"ten"; break;                 // truncated json
            case 1:  line = "[1,2,3]"; break;                                            // array root
            case 2:  line = "\"just a string\""; break;                                 // string root
            case 3:  line = "42"; break;                                                // number root
            case 4:  line = "{\"op\":\"engine.infer\",\"prompt\":\"\",\"n_predict\":1}"; break; // empty prompt
            case 5:  line = "{\"op\":\"engine.infer\",\"prompt\":\"hi\",\"n_predict\":0}"; break; // range
            case 6:  // apply_full one byte short -> exact_length_required / misaligned
            {
                long sz = std::max(1L, t.nbytes - 1);
                std::vector<uint8_t> data = rand_bytes(size_t(sz));
                if (!write_file_bytes(full_path, data)) { record("edge.short", "any", full_path, "<fail>", "any"); continue; }
                line = "{\"op\":\"weights.apply_full\",\"tensor\":\"" + t.name + "\",\"file\":\"" + full_path + "\"}";
                run_op("edge.short_full", "false", line);
                continue;
            }
            case 7:  // apply_full wrong base sha (all zeros)
            {
                std::vector<uint8_t> data = rand_bytes(size_t(t.nbytes));
                if (!write_file_bytes(full_path, data)) { record("edge.badbase", "any", full_path, "<fail>", "any"); continue; }
                line = "{\"op\":\"weights.apply_full\",\"tensor\":\"" + t.name + "\",\"file\":\"" + full_path +
                       "\",\"base_sha\":\"0000000000000000000000000000000000000000000000000000000000000000\"}";
                run_op("edge.wrong_basesha", "false", line);
                continue;
            }
            case 8:  // bad-magic wlx
            {
                std::vector<uint8_t> bad = {'N','O','T','A', 'W','L','X','F','I','L','E'};
                if (!write_file_bytes(wlx_path, bad)) { record("edge.badmagic", "any", wlx_path, "<fail>", "any"); continue; }
                line = "{\"op\":\"weights.apply\",\"wlx_file\":\"" + wlx_path + "\"}";
                run_op("edge.bad_magic_wlx", "false", line);
                continue;
            }
            default: // read with out-of-bounds extent (deterministic refusal)
                line = "{\"op\":\"weights.read\",\"extents\":[{\"tensor\":\"" + t.name +
                       "\",\"mem_offset\":0,\"size\":" + std::to_string(t.nbytes + 4096) + "}]}";
                run_op("edge.oob_read", "false", line);
                continue;
            }
            run_op("edge#" + std::to_string(k), "false", line);
        }
        } catch (const std::bad_alloc &) {
            n_ops++;
            n_viol++;
            record("oom.skip", "any", "<bad_alloc skipped at op " + std::to_string(n_ops) + ">", "<skipped>", "violation");
            if (violations.size() < 50) violations.push_back("oom: bad_alloc at op " + std::to_string(n_ops));
            fprintf(stderr, "drvfuzz: bad_alloc at op %ld -- recorded as skip/violation\n", n_ops);
        }
    }

    // ---- quit ----
    {
        std::string resp;
        bool got = send("{\"op\":\"quit\"}", resp);
        json r;
        bool ok_quit = false;
        if (got) { try { r = json::parse(resp); ok_quit = r.value("ok", false); } catch (...) {} }
        n_ops++;
        record("quit", "true", "{\"op\":\"quit\"}", resp.substr(0, 256), ok_quit ? "pass" : "violation");
        if (!ok_quit) n_viol++; else n_pass++;
    }
    int exit_code = proc.wait_exit(10000);
    proc.close_all();

    // ---- summary ----
    json summary;
    summary["tool"] = "drvfuzz";
    summary["seed"] = seed;
    summary["model"] = model;
    summary["profile"] = profile;
    summary["ops"] = n_ops;
    summary["pass"] = n_pass;
    summary["any"] = n_any;
    summary["violations"] = n_viol;
    summary["crashes"] = n_crash;
    summary["driver_exit_code"] = exit_code;
    summary["violation_samples"] = violations;
    bool pass = (n_viol == 0 && n_crash == 0 && exit_code == 0);
    summary["verdict"] = pass ? "PASS" : "FAIL";
    std::cout << summary.dump(2) << std::endl;
    if (!transcript.empty()) fprintf(stderr, "drvfuzz: transcript -> %s\n", transcript.c_str());
    fprintf(stderr, "drvfuzz: %s ops=%d pass=%d any=%d violations=%d crashes=%d exit=%d verdict=%s\n",
            pass ? "PASS" : "FAIL", int(n_ops), int(n_pass), int(n_any), int(n_viol), int(n_crash),
            exit_code, pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}

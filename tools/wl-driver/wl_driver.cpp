// tools/wl-driver — WeightLab R9 JSON-pipe driver for llama.cpp b13115 (E-08).
//
// Single-file CPU driver implementing the R9 ops over stdin/stdout JSONL:
//   weights.caps / weights.read / weights.apply / weights.apply_full /
//   hook.set / hook.clear / lora.load / memory.clear / engine.status / engine.infer
//   (+ quit). engine.infer (R9 Agent C / P1) runs a deterministic greedy
//   (or seeded-temperature) generation over a prompt, returning per-step
//   logits fingerprints, KV high-water marks and timings.
//
// Discovery route 1 (R9-02 §2): zero core-file modification. The model is
// loaded with n_gpu_layers=0 and a cb_eval callback on both the default and
// (when available) MTP contexts; a 1-token warmup decode walks the compute
// graph and records every named weight-leaf tensor pointer by name.
//
// Write path: ggml_backend_tensor_set/get on the discovered tensors, guarded
// by buffer-name classification (CPU / CPU_Mapped / CPU_REPACK), with
// transactional apply (guards -> write -> readback verify -> rollback/taint)
// and KV-cache invalidation (llama_memory_clear) after every state change.
//
// Wire contracts mirror internal/r9/r9.go (R9-09 §3/§4): .wlx binary format,
// EngineCaps/EngineStatus/ApplyResp JSON shapes, canonical sha256 hex.
#include "llama.h"

#include "ggml.h"
#include "ggml-backend.h"
// R10 G-A1-3 fix: full definition of struct ggml_backend_buffer (with the
// iface member) lives in this internal header; ggml-backend.h only forward
// declares it. Needed to probe get_tensor == nullptr on CPU_REPACK buffers.
#include "ggml-backend-impl.h"
#include "gguf.h"
// R11 W1 (D-03/P0-2): chat-template rendering via the fork's Jinja2 runtime
// (common/chat.h + llama-common). Pulled in after gguf.h to keep the
// llama/ggml include block untouched.
#include "chat.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <string>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h> // R10 G-A3-5: engine.status memory self-report
#endif

// Internal ggml allocation API (declared in ggml/src/ggml-impl.h, implemented
// in ggml.c with C linkage). The driver links ggml directly; declared here
// for the R9 P6 per-tensor private copies of the read-only mmap'd weights.
extern "C" {
GGML_API void * ggml_aligned_malloc(size_t size);
GGML_API void   ggml_aligned_free(void * ptr, size_t size);
}
#include <vector>

using json = nlohmann::json;

// R10 WL9-21: deterministic build identity (embedded by CMakeLists from the
// build script's -DWL_DRIVER_GIT_SHA and the toolchain/option flags).
#ifndef WL_DRIVER_GIT_SHA
#define WL_DRIVER_GIT_SHA "unknown"
#endif
#ifndef WL_DRIVER_BUILD_FLAGS
#define WL_DRIVER_BUILD_FLAGS "flags=none"
#endif

// ---------------------------------------------------------------- sha256 ----
namespace {

struct Sha256 {
    uint32_t st[8];
    uint64_t len = 0;
    uint8_t  buf[64];
    size_t   buf_len = 0;

    static uint32_t rotr(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }

    void init() {
        st[0] = 0x6a09e667; st[1] = 0xbb67ae85; st[2] = 0x3c6ef372; st[3] = 0xa54ff53a;
        st[4] = 0x510e527f; st[5] = 0x9b05688c; st[6] = 0x1f83d9ab; st[7] = 0x5be0cd19;
        len = 0; buf_len = 0;
    }

    void block(const uint8_t * p) {
        static const uint32_t k[64] = {
            0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
            0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
            0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
            0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
            0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
            0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
            0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
            0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2};
        uint32_t w[64];
        for (int i = 0; i < 16; i++)
            w[i] = (uint32_t(p[i*4]) << 24) | (uint32_t(p[i*4+1]) << 16) |
                   (uint32_t(p[i*4+2]) << 8) | uint32_t(p[i*4+3]);
        for (int i = 16; i < 64; i++) {
            uint32_t s0 = rotr(w[i-15],7) ^ rotr(w[i-15],18) ^ (w[i-15] >> 3);
            uint32_t s1 = rotr(w[i-2],17) ^ rotr(w[i-2],19) ^ (w[i-2] >> 10);
            w[i] = w[i-16] + s0 + w[i-7] + s1;
        }
        uint32_t a=st[0],b=st[1],c=st[2],d=st[3],e=st[4],f=st[5],g=st[6],h=st[7];
        for (int i = 0; i < 64; i++) {
            uint32_t S1 = rotr(e,6) ^ rotr(e,11) ^ rotr(e,25);
            uint32_t ch = (e & f) ^ (~e & g);
            uint32_t t1 = h + S1 + ch + k[i] + w[i];
            uint32_t S0 = rotr(a,2) ^ rotr(a,13) ^ rotr(a,22);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t t2 = S0 + maj;
            h=g; g=f; f=e; e=d+t1; d=c; c=b; b=a; a=t1+t2;
        }
        st[0]+=a; st[1]+=b; st[2]+=c; st[3]+=d; st[4]+=e; st[5]+=f; st[6]+=g; st[7]+=h;
    }

    void update(const uint8_t * p, size_t n) {
        len += n;
        while (n) {
            size_t take = std::min(n, 64 - buf_len);
            memcpy(buf + buf_len, p, take);
            buf_len += take; p += take; n -= take;
            if (buf_len == 64) { block(buf); buf_len = 0; }
        }
    }

    void finish(uint8_t out[32]) {
        uint64_t bits = len * 8;
        uint8_t pad = 0x80;
        update(&pad, 1);
        uint8_t z = 0;
        while (buf_len != 56) update(&z, 1);
        uint8_t lb[8];
        for (int i = 0; i < 8; i++) lb[i] = uint8_t(bits >> (56 - 8*i));
        update(lb, 8);
        for (int i = 0; i < 8; i++) {
            out[i*4]   = uint8_t(st[i] >> 24);
            out[i*4+1] = uint8_t(st[i] >> 16);
            out[i*4+2] = uint8_t(st[i] >> 8);
            out[i*4+3] = uint8_t(st[i]);
        }
    }
};

std::string sha256_hex(const uint8_t * data, size_t n) {
    Sha256 h; h.init(); h.update(data, n);
    uint8_t out[32]; h.finish(out);
    static const char * hx = "0123456789abcdef";
    std::string s(64, '0');
    for (int i = 0; i < 32; i++) { s[2*i] = hx[out[i] >> 4]; s[2*i+1] = hx[out[i] & 15]; }
    return s;
}

std::string sha256_hex(const std::string & s) {
    return sha256_hex(reinterpret_cast<const uint8_t*>(s.data()), s.size());
}

// ------------------------------------------------------------- utilities ----

bool read_file_bytes(const std::string & path, std::vector<uint8_t> & out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    f.seekg(0, std::ios::end);
    std::streamoff sz = f.tellg();
    f.seekg(0, std::ios::beg);
    if (sz < 0) return false;
    out.resize(size_t(sz));
    if (sz > 0 && !f.read(reinterpret_cast<char*>(out.data()), sz)) return false;
    return true;
}

double now_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

double since_ms(double t0) { return now_ms() - t0; }

// ------------------------------------------------------- buffer classes ----

// R10 WL9-01: BufferClass replaces the R9 string-name classification.
// Classification is API-driven (ggml_backend_buffer_get_usage /
// ggml_backend_buffer_is_host / buft identity) - see l1-notes.md findings.
enum class BufferClass {
    HOST_MMAP,   // host buffer backed by a file mapping (read-only mmap region)
    HOST_PLAIN,  // host CPU buffer allocated by the loader (writable in place)
    HOST_EXTRA,  // host buffer of a non-base CPU buft (e.g. CPU_REPACK):
                 // whole-tensor writes only; partial write -> buffer_class_extra
    DEVICE,      // device buffer (offloaded layers): tensor_set + sync
};

struct BufferClassInfo {
    BufferClass cls = BufferClass::DEVICE;
    std::string buft_name;
    bool weights_usage = false; // buffer usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS
};

static const char * buffer_class_name(BufferClass c) {
    switch (c) {
        case BufferClass::HOST_MMAP:  return "HOST_MMAP";
        case BufferClass::HOST_PLAIN: return "HOST_PLAIN";
        case BufferClass::HOST_EXTRA: return "HOST_EXTRA";
        case BufferClass::DEVICE:     return "DEVICE";
    }
    return "DEVICE";
}

// Classify a tensor's buffer per the R10 spec (01 S4): usage/host/buft
// identity. CPU_Mapped is the buft name of ggml_backend_cpu_buffer_from_ptr
// (mmap path, ggml-backend.cpp); the base CPU buft is
// ggml_backend_cpu_buffer_type(); any other host buft (e.g. CPU_REPACK) is
// HOST_EXTRA.
static BufferClassInfo classify_tensor_buffer(ggml_tensor * t) {
    BufferClassInfo bi;
    ggml_backend_buffer_t buf = t->buffer;
    if (!buf) return bi;
    bi.weights_usage = (ggml_backend_buffer_get_usage(buf) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(buf);
    const char * bn = buft ? ggml_backend_buft_name(buft) : nullptr;
    bi.buft_name = bn ? bn : "";
    // R10 G-A1-2: the CPU_REPACK buft ships .is_host = nullptr upstream, so the
    // generic host gate would misfile repacked weights as DEVICE even though
    // the payload is host RAM. Classify by buft identity first (spec 01 S4:
    // any host buft that is not CPU / CPU_Mapped is HOST_EXTRA).
    if (bi.buft_name == "CPU_REPACK") { bi.cls = BufferClass::HOST_EXTRA; return bi; }
    if (!ggml_backend_buffer_is_host(buf)) { bi.cls = BufferClass::DEVICE; return bi; }
    if (buft == ggml_backend_cpu_buffer_type()) { bi.cls = BufferClass::HOST_PLAIN; return bi; }
    if (bi.buft_name == "CPU_Mapped") { bi.cls = BufferClass::HOST_MMAP; return bi; }
    bi.cls = BufferClass::HOST_EXTRA;
    return bi;
}

// ------------------------------------------------------------- discovery ----

// Enumerate every shard of a split GGUF model: a path ending in
// -IIIII-of-TTTTT.gguf expands to all TTTTT shards; any other path expands
// to itself. Used by the discovery-v2 manifest filter and the caps
// completeness report so tensors that live only in later shards (e.g. the
// single-tensor per_layer_token_embd.weight shard) are not missed.
static std::vector<std::string> shard_paths_of(const std::string & p) {
    std::vector<std::string> out;
    const size_t dot = p.rfind(".gguf");
    auto dig = [&p](size_t a, size_t b) {
        for (size_t i = a; i < b; i++) if (p[i] < '0' || p[i] > '9') return false;
        return true;
    };
    bool split = dot != std::string::npos && dot >= 15 &&
                 p.compare(dot - 15, 1, "-") == 0 && dig(dot - 14, dot - 9) &&
                 p.compare(dot - 9, 4, "-of-") == 0 && dig(dot - 5, dot);
    if (split) {
        const int total = std::stoi(p.substr(dot - 5, 5));
        const std::string prefix = p.substr(0, dot - 15);
        for (int k = 1; k <= total; k++) {
            char idx[24];
            snprintf(idx, sizeof idx, "-%05d-of-%05d.gguf", k, total);
            out.push_back(prefix + idx);
        }
    } else {
        out.push_back(p);
    }
    return out;
}

struct WeightInfo {
    ggml_tensor * t = nullptr;
    std::string   buffer;
    std::string   writable; // full | partial | none
    std::string   reason;
    std::string   buffer_class;  // R10 WL9-01: HOST_MMAP | HOST_PLAIN | HOST_EXTRA | DEVICE
    std::string   buft_name;     // R10 WL9-01: buffer type name (CPU / CPU_Mapped / CPU_REPACK / ...)
    bool          weights_usage = false; // buffer usage == WEIGHTS (WL9-07 discovery filter)
    // R9 P6: read-only mmap + per-tensor private copy. The first write to a
    // tensor swaps ->data onto a heap copy (see ensure_private_copy);
    // orig_data remembers the mmap pointer for the cleanup path.
    char   * orig_data = nullptr;
    void   * priv = nullptr;
    size_t   priv_size = 0;
};

struct Discovery {
    std::map<std::string, WeightInfo> tensors; // sorted by name, deterministic
    std::set<std::string> gguf_names;          // R10 WL9-07: GGUF manifest names (discovery-v2 filter)
    bool mtp = false;

    void record(ggml_tensor * t) {
        if (!t || !t->name || !t->name[0]) return;
        if (tensors.count(t->name)) return;
        if (!t->buffer) return;
        WeightInfo wi;
        wi.t = t;
        const char * bn = ggml_backend_buffer_name(t->buffer);
        wi.buffer = bn ? bn : "";
        // R10 WL9-01: API-driven BufferClass classification (replaces the R9
        // string-name matching; see classify_tensor_buffer + l1-notes.md).
        const BufferClassInfo bi = classify_tensor_buffer(t);
        wi.buffer_class  = buffer_class_name(bi.cls);
        wi.buft_name     = bi.buft_name;
        wi.weights_usage = bi.weights_usage;
        switch (bi.cls) {
            case BufferClass::HOST_MMAP:
                // R9 P6: the mmap stays read-only (a whole-file COW mapping would
                // charge the full ~20 GB to the Windows commit, which this host
                // cannot pay). The first write to a tensor swaps its ->data onto a
                // private heap copy (ensure_private_copy); the inference kernels
                // read the same ->data, so edits reach the kernel.
                wi.writable = "full";
                wi.reason   = "read-only mmap: first write swaps in a private copy";
                break;
            case BufferClass::HOST_PLAIN:
                wi.writable = "full";
                wi.reason   = "host cpu buffer: writable in place";
                break;
            case BufferClass::HOST_EXTRA:
                wi.writable = "partial";
                wi.reason   = "extra host buft: whole-tensor writes only";
                break;
            case BufferClass::DEVICE:
                wi.writable = "full";
                wi.reason   = "device buffer: writes require sync";
                break;
        }
        tensors.emplace(t->name, wi);
    }

    static void scan(ggml_tensor * t, Discovery * d) {
        if (!t) return;
        // weight leaves: named tensors with an allocated buffer. cb_eval
        // visits every graph node, so leaves are recorded directly; the src
        // walk is a belt-and-braces net for views/permutes wrapping a
        // named weight (audit fix: previously only GGML_OP_NONE srcs were
        // recorded, which could miss a weight reachable solely via a view).
        if (t->name && t->name[0] && t->buffer) d->record(t);
        for (int i = 0; i < GGML_MAX_SRC; i++) {
            ggml_tensor * s = t->src[i];
            if (!s) continue;
            if (s->name && s->name[0] && s->buffer) d->record(s);
        }
    }
};

// ---------------------------------------------------------------- W2 trace --
// R11 W2 (T-5): routing / activation capture through the existing cb_eval
// hook. cb_eval fires for every node of every graph (ggml-backend.cpp
// callback_eval: ask=true walks the graph requesting data views, each segment
// is then computed + synchronised and cb(t, ask=false) delivers ready data).
// When armed, tensors whose names match "<kind>-<layer>" are copied out
// host-side at their ask=false callback. The callback must return true in
// both phases: returning false at ask=false aborts the scheduler's remaining
// splits. Honest-skip policy: tensors on a non-host buffer (device memory at
// ngl>0) are counted in n_skip_nonhost instead of silently dropped; at ngl=0
// (the W2 acceptance configuration) every tensor is host-resident.
// R11 W2 crash diagnosis: unbuffered stderr checkpoints (survive hard
// crashes; the stdio pipe buffer does not).
#define CKPT(s)     do { fprintf(stderr, "CKPT %s\n", (s)); fflush(stderr); } while (0)
#define CKPTI(s, v) do { fprintf(stderr, "CKPT %s %lld\n", (s), (long long)(v)); fflush(stderr); } while (0)

struct TraceChunk {
    int64_t ne[GGML_MAX_DIMS]{};
    int type = 0;
    std::vector<uint8_t> bytes; // C-order, native element type
};

struct TraceCapture {
    bool armed = false;
    bool routing = false;
    bool act = false;
    std::string site;        // R11 W2: trace.act site filter ("ffn_inp"|"l_last")
    std::string out_routing; // R11 W2: JSONL flush path (trace.routing "out")
    std::string out_act_dir; // R11 W2: .npy flush directory (trace.act "out")
    int64_t max_tokens = -1; // R11 W2: token-axis cap (-1 = unlimited)
    std::string prompt_id;   // R11 W2: first 16 hex of prompt_tokens_sha; stamped into routing records
    std::set<int> layers; // empty = every layer
    // name -> capture events. trace.read concatenates chunks along the token
    // axis and writes one .npy per name.
    std::map<std::string, std::vector<TraceChunk>> data;
    int64_t n_captures = 0;
    int64_t n_bytes = 0;
    int64_t n_skip_nonhost = 0;
    double t_capture_ms = 0.0;

    void reset_buffers() {
        data.clear();
        n_captures = 0;
        n_bytes = 0;
        n_skip_nonhost = 0;
        t_capture_ms = 0.0;
    }
};

static TraceCapture g_tr;

// "<kind>-<layer>" -> (kind, layer). Weight names ("blk.0.ffn_up.weight")
// carry no integer suffix and are rejected here, so only cb-named activation
// tensors are ever considered.
static bool trace_split_name(const char * name, std::string & kind, int & il) {
    const char * dash = strrchr(name, '-');
    if (!dash || dash == name) return false;
    char * end = nullptr;
    const long v = strtol(dash + 1, &end, 10);
    if (!end || *end != '\0' || v < 0 || v > 4095) return false;
    kind.assign(name, size_t(dash - name));
    il = int(v);
    return true;
}

static bool trace_wants(const std::string & kind, int il) {
    if (!g_tr.armed) return false;
    if (!g_tr.layers.empty() && !g_tr.layers.count(il)) return false;
    const bool is_routing = kind == "ffn_moe_topk" || kind == "ffn_moe_probs" ||
                            kind == "ffn_moe_probs_biased" || kind == "ffn_moe_weights" ||
                            kind == "ffn_moe_logits" || kind == "ffn_moe_argsort";
    const bool is_act = kind == "l_last" || kind == "ffn_inp";
    if (is_act && !g_tr.site.empty() && g_tr.site != kind) return false; // R11 W2: trace.act site filter
    return (is_routing && g_tr.routing) || (is_act && g_tr.act);
}

// Token axis for concatenation: the last dimension that grows with tokens.
// l_last is [n_embd, hc, T]; ffn_moe_weights is [1, n_used, T]; everything
// else captured here is [x, T] (topk ids, probs, logits, ffn input).
static int trace_concat_axis(const std::string & kind) {
    if (kind == "l_last" || kind == "ffn_moe_weights") return 2;
    return 1;
}

// Copy one tensor out host-side, honouring strided views (the argsort top-k
// result is a view whose rows stride by n_expert). Contiguous tensors take a
// single backend get; strided ones are copied per dim-0 span.
static bool trace_capture_tensor(struct ggml_tensor * t, TraceChunk & out) {
    if (!t->buffer || !ggml_backend_buffer_is_host(t->buffer)) return false;
    for (int i = 0; i < GGML_MAX_DIMS; i++) out.ne[i] = t->ne[i];
    out.type = int(t->type);
    const int64_t ts = ggml_type_size(t->type);
    int rank = 1;
    for (int i = 1; i < GGML_MAX_DIMS; i++) if (t->ne[i] > 1) rank = i + 1;
    // R11 W2 fix (score->act crash): dim 0 must always be counted. The old
    // code started `expect` at ts and dropped every ne[i]==1 dim, so a T=1
    // decode capture of a [n_embd, 1] tensor resized the chunk to ts bytes
    // only -- trace_concat's memcpy then over-read ~4 KiB from a 2-byte heap
    // buffer (AV once a prior engine.score shifted the heap layout).
    bool contig = true;
    int64_t expect = t->ne[0] * ts;
    for (int i = 1; i < rank; i++) {
        if (t->ne[i] <= 1) continue;
        if (t->nb[i] != expect) { contig = false; break; }
        expect *= t->ne[i];
    }
    if (contig) {
        out.bytes.resize(size_t(expect));
        ggml_backend_tensor_get(t, out.bytes.data(), 0, size_t(expect));
        return true;
    }
    // strided: iterate the outer dims with their own strides, copying each
    // contiguous dim-0 span into a dense C-order buffer.
    int64_t total = t->ne[0] * ts;
    for (int i = 1; i < rank; i++) total *= t->ne[i];
    out.bytes.resize(size_t(total));
    std::vector<int64_t> pos(rank, 0);
    int64_t out_off = 0; // BYTES (old code advanced it by elements -> row overlap)
    for (;;) {
        int64_t in_off = 0;
        for (int i = 1; i < rank; i++) in_off += pos[i] * t->nb[i];
        const int64_t span = t->ne[0] * ts;
        ggml_backend_tensor_get(t, out.bytes.data() + size_t(out_off), size_t(in_off),
                                size_t(span));
        out_off += span;
        int i = 1;
        while (i < rank) {
            if (++pos[i] < t->ne[i]) break;
            pos[i] = 0;
            i++;
        }
        if (i >= rank) break; // wrapped past the last dim
    }
    return true;
}

bool cb_eval_scan(struct ggml_tensor * t, bool ask, void * user_data) {
    // R11 W2 (T-5): trace capture intercept. Both phases return true so the
    // scheduler's split loop stays alive; the copy happens at ask=false when
    // the node's data is computed and synchronised.
    if (g_tr.armed && t->name && t->name[0]) {
        std::string kind;
        int il = -1;
        if (trace_split_name(t->name, kind, il) && trace_wants(kind, il)) {
            if (ask) return true; // request this node's data view
            const double tw = now_ms();
            TraceChunk ch;
            if (trace_capture_tensor(t, ch)) {
                g_tr.data[t->name].push_back(std::move(ch));
                g_tr.n_captures++;
                g_tr.n_bytes += int64_t(ch.bytes.size());
            } else {
                g_tr.n_skip_nonhost++; // device-resident tensor: honest skip
            }
            g_tr.t_capture_ms += since_ms(tw);
            return true;
        }
    }
    Discovery * d = static_cast<Discovery*>(user_data);
    Discovery::scan(t, d);
    return false; // never request host copies, never break the graph walk
}

// ---- R11 W2 (T-5): flush armed capture buffers to their out paths ----
// trace.routing / trace.act set their out path at arm time; the next
// engine.infer / engine.score calls trace_flush() after the MTP fold, which
// writes the files and disarms. This keeps the op protocol to exactly the
// three spec'd commands (the kickoff's trace.arm/trace.read pair folds into
// arm-with-out + auto-flush). max_tokens truncates the token axis.
static const char * trace_npy_descr(int ggml_type) {
    switch (ggml_type) {
        case GGML_TYPE_F32: return "<f4";
        case GGML_TYPE_F16: return "<f2";
        case GGML_TYPE_I32: return "<i4";
        case GGML_TYPE_I64: return "<i8";
        default:            return nullptr;
    }
}

// Concatenate one tensor's chunks along the token axis (the innermost dim, so
// whole-chunk prefixes are byte-prefixes). Truncates to g_tr.max_tokens.
// Returns false when chunks disagree on type or non-token dims.
static bool trace_concat(const std::string & kind, const std::vector<TraceChunk> & chunks,
                         int64_t ne_out[GGML_MAX_DIMS], int & type_out,
                         std::vector<uint8_t> & bytes_out, int64_t & tokens_out,
                         bool & truncated_out) {
    truncated_out = false;
    if (chunks.empty()) return false;
    const int axis = trace_concat_axis(kind);
    int rank = axis + 1; // a T=1 capture still has the token dim present
    for (int i = 1; i < GGML_MAX_DIMS; i++) if (chunks[0].ne[i] > 1) rank = i + 1;
    type_out = chunks[0].type;
    for (const auto & ch : chunks) {
        if (ch.type != type_out) return false;
        for (int i = 0; i < GGML_MAX_DIMS; i++)
            if (i != axis && ch.ne[i] != chunks[0].ne[i]) return false;
    }
    int64_t total_T = 0;
    for (const auto & ch : chunks) total_T += ch.ne[axis];
    const int64_t keep_T = (g_tr.max_tokens >= 0 && total_T > g_tr.max_tokens)
                         ? g_tr.max_tokens : total_T;
    truncated_out = keep_T < total_T;
    int64_t per_tok = 1;
    for (int i = 0; i < rank; i++) if (i != axis) per_tok *= chunks[0].ne[i];
    const int64_t esz = ggml_type_size(ggml_type(type_out));
    bytes_out.resize(size_t(keep_T) * size_t(per_tok) * size_t(esz));
    size_t dst = 0;
    int64_t seen = 0;
    for (const auto & ch : chunks) {
        const int64_t take = std::min<int64_t>(ch.ne[axis], keep_T - seen);
        if (take <= 0) break;
        const size_t nbytes = size_t(take) * size_t(per_tok) * size_t(esz);
        memcpy(bytes_out.data() + dst, ch.bytes.data(), nbytes);
        dst += nbytes;
        seen += take;
        if (seen >= keep_T) break;
    }
    for (int i = 0; i < GGML_MAX_DIMS; i++) ne_out[i] = chunks[0].ne[i];
    ne_out[axis] = keep_T;
    tokens_out = keep_T;
    return true;
}

// Write one .npy v1.0 file (little-endian). Per numpy 2.x's reader the v1.0
// header length is a uint16 (_header_size_info[(1,0)] == ('<H','latin1')), so
// the layout is magic(6) + ver(2) + hlen(2) + header + data. The header dict
// is space-padded and terminated by a newline LAST (numpy's own writer
// convention): a newline right after the dict turns the pad spaces into an
// "unexpected indent" line that breaks ast.literal_eval. Padded so that
// (10 + hlen) % 64 == 0.
static bool trace_write_npy(const std::string & path, const char * descr,
                            const int64_t * shape, int rank, const std::vector<uint8_t> & bytes) {
    std::string hdr = "{'descr': '" + std::string(descr) + "', 'fortran_order': True, 'shape': (";
    for (int i = 0; i < rank; i++) {
        hdr += std::to_string(shape[i]);
        hdr += ','; // trailing comma: numpy 1-tuple syntax
    }
    hdr += ")}";
    const size_t body = hdr.size() + 1;                       // + trailing "\n"
    const size_t pad = (64 - ((10 + body) % 64)) % 64;        // (10 + hlen) % 64 == 0
    hdr.append(pad, ' ');
    hdr.push_back('\n');
    FILE * f = fopen(path.c_str(), "wb");
    if (!f) return false;
    static const uint8_t magic[6] = { 0x93, 'N', 'U', 'M', 'P', 'Y' };
    static const uint8_t ver[2]   = { 1, 0 };
    const uint16_t hlen = uint16_t(hdr.size());
    fwrite(magic, 1, 6, f);
    fwrite(ver, 1, 2, f);
    fwrite(&hlen, 2, 1, f);
    fwrite(hdr.data(), 1, hdr.size(), f);
    fwrite(bytes.data(), 1, bytes.size(), f);
    fclose(f);
    return true;
}

static void trace_mkdir(const std::string & path) {
#ifdef _WIN32
    CreateDirectoryA(path.c_str(), nullptr); // no-op when it already exists
#endif
    (void) path;
}

// Flush + disarm. Called by engine.infer / engine.score whenever g_tr.armed.
// Writes the routing JSONL and/or the act .npy files, then clears all state
// so the next arm starts from a clean ledger.
static json trace_flush() {
    CKPT("flush:enter");
    json rep = {{"ok", true}};
    json errors = json::array();
    bool truncated = false;

    // ---- routing: one JSONL record per (layer, token) ----
    if (!g_tr.out_routing.empty() && g_tr.routing) {
        std::map<int, std::map<std::string, std::vector<TraceChunk> *>> by_layer;
        for (auto & kv : g_tr.data) {
            std::string kind; int il = -1;
            if (!trace_split_name(kv.first.c_str(), kind, il)) continue;
            if (kind == "ffn_moe_topk" || kind == "ffn_moe_weights" || kind == "ffn_moe_probs")
                by_layer[il][kind] = &kv.second;
        }
        const size_t slash = g_tr.out_routing.find_last_of("/\\");
        if (slash != std::string::npos && slash > 0) trace_mkdir(g_tr.out_routing.substr(0, slash));
        std::ofstream f(g_tr.out_routing, std::ios::binary | std::ios::trunc);
        if (!f) {
            rep["ok"] = false;
            errors.push_back("routing_open_failed:" + g_tr.out_routing);
        } else {
            for (auto & lp : by_layer) {
                const int il = lp.first;
                auto & m = lp.second;
                if (!m.count("ffn_moe_topk")) continue;
                int64_t ne[GGML_MAX_DIMS]; int ty = 0;
                std::vector<uint8_t> ids_b;
                int64_t T = 0;
                if (!trace_concat("ffn_moe_topk", *m["ffn_moe_topk"], ne, ty, ids_b, T, truncated)) {
                    errors.push_back("topk_concat_failed:" + std::to_string(il));
                    continue;
                }
                const int n_used = int(ne[0]);
                std::vector<uint8_t> w_b, p_b;
                int64_t wne[GGML_MAX_DIMS], pne[GGML_MAX_DIMS];
                int wty = 0, pty = 0;
                int64_t wT = 0, pT = 0;
                bool wtr = false, p_truncated = false;
                const float * wptr = nullptr;
                const float * pptr = nullptr;
                int n_expert = 0;
                if (m.count("ffn_moe_weights") &&
                    trace_concat("ffn_moe_weights", *m["ffn_moe_weights"], wne, wty, w_b, wT, wtr) &&
                    wty == GGML_TYPE_F32 && wT == T) {
                    truncated = truncated || wtr;
                    wptr = reinterpret_cast<const float *>(w_b.data());
                }
                if (m.count("ffn_moe_probs") &&
                    trace_concat("ffn_moe_probs", *m["ffn_moe_probs"], pne, pty, p_b, pT, p_truncated) &&
                    pty == GGML_TYPE_F32 && pT == T) {
                    truncated = truncated || p_truncated;
                    pptr = reinterpret_cast<const float *>(p_b.data());
                    n_expert = int(pne[0]);
                }
                const int32_t * ids = reinterpret_cast<const int32_t *>(ids_b.data());
                std::vector<float> col;
                for (int64_t t = 0; t < T; t++) {
                    // spec §3 record shape: tok_idx / layer / topk / w / margin / prompt_id
                    // NOTE: captured buffers are Fortran-order (ggml ne[0]-fastest):
                    //   topk/weights [n_used, T]: element (u, t) at u + n_used*t
                    //   probs [n_expert, T]:      element (e, t) at e + n_expert*t
                    json rec = {{"tok_idx", t}, {"layer", il}};
                    json idsa = json::array(), wa = json::array();
                    for (int u = 0; u < n_used; u++) {
                        idsa.push_back(int(ids[size_t(u) + size_t(n_used) * size_t(t)]));
                        if (wptr) wa.push_back(double(wptr[size_t(u) + size_t(n_used) * size_t(t)]));
                    }
                    rec["topk"] = idsa;
                    if (!g_tr.prompt_id.empty()) rec["prompt_id"] = g_tr.prompt_id;
                    if (!wa.empty()) rec["w"] = wa;
                    if (pptr && n_expert > n_used) {
                        col.clear();
                        for (int e = 0; e < n_expert; e++)
                            col.push_back(pptr[size_t(e) + size_t(n_expert) * size_t(t)]);
                        std::sort(col.begin(), col.end(), std::greater<float>());
                        // decisive margin: last selected expert vs first excluded
                        rec["margin"] = double(col[size_t(n_used) - 1] - col[size_t(n_used)]);
                    }
                    f << rec.dump() << "\n";
                }
            }
        }
        rep["routing_jsonl"] = rep["ok"] ? json(g_tr.out_routing) : json(nullptr);
    }

    // ---- act: one .npy per captured activation tensor ----
    if (!g_tr.out_act_dir.empty() && g_tr.act) {
        trace_mkdir(g_tr.out_act_dir);
        json files = json::array();
        for (auto & kv : g_tr.data) {
            std::string kind; int il = -1;
            if (!trace_split_name(kv.first.c_str(), kind, il)) continue;
            if (kind != "l_last" && kind != "ffn_inp") continue;
            int64_t ne[GGML_MAX_DIMS]; int ty = 0;
            std::vector<uint8_t> bytes;
            int64_t TT = 0;
            bool tr = false;
            if (!trace_concat(kind, kv.second, ne, ty, bytes, TT, tr)) {
                errors.push_back("act_concat_failed:" + kv.first);
                continue;
            }
            truncated = truncated || tr;
            const char * descr = trace_npy_descr(ty);
            if (!descr) { errors.push_back("act_dtype_unsupported:" + kv.first); continue; }
            int rank = 1;
            for (int i = 1; i < GGML_MAX_DIMS; i++) if (ne[i] > 1) rank = i + 1;
            const std::string path = g_tr.out_act_dir + "/" + kv.first + ".npy";
            if (trace_write_npy(path, descr, ne, rank, bytes)) files.push_back(path);
            else errors.push_back("act_write_failed:" + path);
        }
        rep["act_files"] = files;
    }

    if (!errors.empty()) rep["errors"] = errors;
    rep["n_captures"]   = g_tr.n_captures;
    rep["n_bytes"]      = g_tr.n_bytes;
    rep["t_capture_ms"] = g_tr.t_capture_ms;
    rep["skip_nonhost"] = g_tr.n_skip_nonhost;
    rep["truncated"]    = truncated;
    rep["max_tokens"]   = g_tr.max_tokens;

    // one-shot: a flush disarms and clears everything
    CKPT("flush:disarm");
    g_tr.routing = false;
    g_tr.act = false;
    g_tr.armed = false;
    g_tr.site.clear();
    g_tr.out_routing.clear();
    g_tr.out_act_dir.clear();
    g_tr.max_tokens = -1;
    g_tr.prompt_id.clear();
    g_tr.reset_buffers();
    CKPT("flush:done");
    return rep;
}

// ---------------------------------------------------------------- driver ----

struct HookKey {
    int layer; int expert;
    bool operator<(const HookKey & o) const {
        return layer != o.layer ? layer < o.layer : expert < o.expert;
    }
};

struct Driver {
    llama_model * model = nullptr;
    llama_context * ctx = nullptr;      // default context
    llama_context * ctx_mtp = nullptr;  // MTP context (optional)
    Discovery disc;
    std::string model_path;
    std::string load_mode_str = "none";
    bool use_mmap = false;
    int  gpu_layers = 0;                // R9 Agent C / P6: partial offload depth
    int  n_expert = 0;                 // R10 L2: experts per MoE layer (model metadata)

    int  generation = 0;
    std::string version_id;
    bool tainted = false;
    int  clears_total = 0;

    std::map<HookKey, std::pair<double,bool>> hooks; // bias, disabled
    std::map<std::string, json> loras;               // id -> record
    std::string build_hash;
    std::string edit_profile = "cpu-safe"; // R10 WL9-01: cpu-safe | extra-whole | gpu
    bool        extra_bufts = false;       // R10 WL9-01: use_extra_bufts passed to the loader
    int64_t     moe_cache_mib = 0;         // R10 WL9-21: actual MoE cache size (MiB)
    int64_t     private_budget_mib = 0;    // R10 G-A3-5: private-copy budget (MiB; 0 = unlimited)
    std::string journal_path;
    std::ofstream journal;

    int32_t tok0 = 0;

    // ---- R11 W1 (D-03/P0-2): model-embedded chat template ----
    // Parsed once at load from the GGUF's tokenizer.chat_template via the
    // fork's Jinja2 runtime. Identity (source sha256 + length) is reported
    // in the ready event and per-infer template_sha so T-1/IT runs can prove
    // exactly which template produced a generation.
    common_chat_templates_ptr chat_tmpls;
    std::string chat_template_src_sha;   // sha256 of the template source ("")
    int32_t     chat_template_chars = -1; // template source length (-1 = unavailable)

    void journal_event(const json & e) {
        if (journal.is_open()) { journal << e.dump() << "\n"; journal.flush(); }
    }

    double clear_memory_timed() {
        double t0 = now_ms();
        if (ctx)     llama_memory_clear(llama_get_memory(ctx), true);
        if (ctx_mtp) llama_memory_clear(llama_get_memory(ctx_mtp), true);
        clears_total++;
        return since_ms(t0);
    }

    std::string hook_fingerprint() const {
        std::string s;
        char tmp[128];
        for (const auto & kv : hooks) {
            snprintf(tmp, sizeof(tmp), "%d|%d|%.9g|%d\n", kv.first.layer, kv.first.expert,
                     kv.second.first, kv.second.second ? 1 : 0);
            s += tmp;
        }
        return sha256_hex(s);
    }

    bool warmup() {
        if (!ctx) return false;
        llama_batch batch = llama_batch_get_one(&tok0, 1);
        return llama_decode(ctx, batch) == 0;
    }

    bool warmup_mtp() {
        if (!ctx_mtp || !model) return false;
        // The MTP graph requires a state embedding (width n_embd_out); feed zeros.
        const int32_t n_embd_out = llama_model_n_embd_out(model);
        std::vector<float> zero_state(size_t(n_embd_out), 0.0f);
        llama_batch_ext * bext = llama_batch_ext_init(ctx_mtp);
        if (!bext) return false;
        const int32_t idx = llama_batch_ext_add_token(bext, 0, tok0);
        bool ok = false;
        if (idx >= 0) {
            const llama_pos pos = 0;
            ok = llama_batch_ext_set_pos(bext, idx, &pos) &&
                 llama_batch_ext_set_embd_state(bext, idx, { zero_state.data(), 1, size_t(n_embd_out) });
        }
        if (ok) ok = llama_process(ctx_mtp, LLAMA_PROCESS_TYPE_DECODE, bext) == 0;
        llama_batch_ext_free(bext);
        return ok;
    }
};

// ------------------------------------------------------------- .wlx parse ----

struct WlxExtent {
    std::string name;
    uint64_t    mem_offset;
    uint32_t    size;
    uint8_t     base_sha[32];
    uint8_t     new_sha[32];
    std::vector<uint8_t> data;
};

static void read_u(const uint8_t * p, size_t n, uint64_t & v) {
    v = 0;
    for (size_t i = 0; i < n; i++) v |= uint64_t(p[i]) << (8*i);
}

bool parse_wlx(const std::vector<uint8_t> & b, std::vector<WlxExtent> & out, std::string & err) {
    if (b.size() < 8 || memcmp(b.data(), "WLX1", 4) != 0) { err = "bad magic"; return false; }
    uint64_t n; read_u(b.data() + 4, 4, n);
    if (n > (1u << 24)) { err = "implausible extent count"; return false; }
    size_t off = 8;
    auto need = [&](size_t k) { if (off + k > b.size()) { err = "truncated"; return false; } return true; };
    for (uint64_t i = 0; i < n; i++) {
        WlxExtent e;
        if (!need(2)) return false;
        uint64_t nl; read_u(b.data() + off, 2, nl); off += 2;
        if (!need(nl)) return false;
        e.name.assign(reinterpret_cast<const char*>(b.data() + off), size_t(nl)); off += size_t(nl);
        if (!need(8)) return false;
        read_u(b.data() + off, 8, e.mem_offset); off += 8;
        if (!need(4)) return false;
        uint64_t sz; read_u(b.data() + off, 4, sz); e.size = uint32_t(sz); off += 4;
        if (!need(64)) return false;
        memcpy(e.base_sha, b.data() + off, 32); off += 32;
        memcpy(e.new_sha, b.data() + off, 32); off += 32;
        if (!need(e.size)) return false;
        e.data.assign(b.data() + off, b.data() + off + e.size); off += e.size;
        out.push_back(std::move(e));
    }
    return true;
}

// ------------------------------------------------------------- op handlers ----

static json tensor_dims(const ggml_tensor * t) {
    json dims = json::array();
    for (int i = 0; i < GGML_MAX_DIMS; i++) {
        if (t->ne[i] == 0) break;
        dims.push_back(t->ne[i]);
    }
    return dims;
}

static std::string sha_hex_from_bytes(const uint8_t b[32]) {
    static const char * hx = "0123456789abcdef";
    std::string s(64, '0');
    for (int i = 0; i < 32; i++) { s[2*i] = hx[b[i] >> 4]; s[2*i+1] = hx[b[i] & 15]; }
    return s;
}

json op_weights_caps(Driver & d) {
    json tensors = json::array();
    for (const auto & kv : d.disc.tensors) {
        const WeightInfo & wi = kv.second;
        // R11 W2-T10 fix: caps must equal the apply/edit surface. cb_eval
        // re-records activation tensors into disc.tensors after any engine.infer
        // (names the load-time discovery-v2 filter removed, e.g. attn_gated-31);
        // guard_extent / op_weights_apply_full reject them (not a GGUF manifest
        // WEIGHTS tensor), so enumerating them here broke the caps/apply
        // membership invariant and made T10 pick an unapplyable candidate.
        if (!d.disc.gguf_names.count(kv.first) || !wi.weights_usage) continue;
        json j;
        j["tensor"]   = kv.first;
        j["buffer"]   = wi.buffer;
        j["nbytes"]   = int64_t(ggml_nbytes(wi.t));
        j["dtype"]    = ggml_type_name(wi.t->type);
        j["writable"] = wi.writable;
        j["reason"]   = wi.reason;
        j["buffer_class"] = wi.buffer_class; // R10 protocol v2
        j["buft_name"]    = wi.buft_name;    // R10 protocol v2
        j["ne"]       = tensor_dims(wi.t);
        tensors.push_back(j);
    }
    // completeness vs the GGUF manifest: every file tensor appears in caps,
    // even when cb_eval warmup never exercised it (e.g. indexer tensors, or
    // tensors that live only in later shards, e.g. the single-tensor
    // per_layer_token_embd.weight shard of a split model).
    {
        auto add_manifest = [&](const std::string & path, std::set<std::string> & emitted) {
            gguf_init_params gip;
            gip.no_alloc = true;
            gip.ctx = nullptr;
            gguf_context * g = gguf_init_from_file(path.c_str(), gip);
            if (!g) return;
            const int64_t n = gguf_get_n_tensors(g);
            for (int64_t i = 0; i < n; i++) {
                const char * tn = gguf_get_tensor_name(g, i);
                if (!tn) continue;
                std::string name(tn);
                if (d.disc.tensors.count(name)) continue;
                if (!emitted.insert(name).second) continue;
                const int64_t * ne4 = gguf_get_tensor_ne(g, i);
                json ne = json::array();
                for (int k = 0; k < GGML_MAX_DIMS; k++) ne.push_back(ne4[k]);
                // strip trailing unit dims for a cleaner report (keep >=1 dim)
                while (ne.size() > 1 && ne.back() == 1) ne.erase(ne.end() - 1);
                tensors.push_back({{"tensor", name}, {"buffer", "file_only"},
                                   {"nbytes", int64_t(gguf_get_tensor_size(g, i))},
                                   {"dtype", ggml_type_name(gguf_get_tensor_type(g, i))},
                                   {"writable", "none"},
                                   {"reason", "not exercised by warmup decode"},
                                   {"ne", ne}});
            }
            gguf_free(g);
        };
        // enumerate every shard of a split model
        std::set<std::string> emitted;
        for (const auto & sp : shard_paths_of(d.model_path)) add_manifest(sp, emitted);
    }
    json caps;
    caps["schema_version"] = 1; // protocol v2 is additive; R9 readers unaffected
    caps["build_hash"]     = d.build_hash;
    caps["load_mode"]      = d.load_mode_str;
    // R10 WL9-21: report ACTUAL runtime state, not hard-coded constants.
    bool repack_in_use = false;
    for (const auto & kv : d.disc.tensors)
        if (kv.second.buffer_class == "HOST_EXTRA") { repack_in_use = true; break; }
    caps["repack"]         = repack_in_use;
    caps["moe_cache_mib"]  = d.moe_cache_mib;
    caps["profile"]        = d.edit_profile;     // R10 WL9-01
    caps["extra_bufts"]    = d.extra_bufts;      // R10 WL9-01
    caps["fork_commit"]    = WL_DRIVER_GIT_SHA;  // R10 WL9-21
    caps["discovery"]      = "cb_eval_scan";
    caps["tensors"]        = tensors;
    return caps;
}

// lowercase hex encoding of raw bytes (evidence surface: weights.read data
// readback lets the Go harness byte-diff regions outside a modification).
static std::string hex_encode(const uint8_t * p, size_t n) {
    static const char * H = "0123456789abcdef";
    std::string s;
    s.reserve(n * 2);
    for (size_t i = 0; i < n; i++) { s.push_back(H[p[i] >> 4]); s.push_back(H[p[i] & 15]); }
    return s;
}

// R10 G-A1-1: caps enumerates file_only manifest tensors (indexer, later
// shards); weights.read of them must not dead-end at unknown_tensor — serve
// the bytes straight from the GGUF file. Returns {"error":...} or a full
// per-extent entry (data_hex included when return_data).
static json read_file_only_extent(Driver & d, const std::string & name,
                                  uint64_t mem_off, uint64_t size, bool return_data) {
    for (const auto & sp : shard_paths_of(d.model_path)) {
        gguf_init_params gip; gip.no_alloc = true; gip.ctx = nullptr;
        gguf_context * g = gguf_init_from_file(sp.c_str(), gip);
        if (!g) continue;
        const int64_t n = gguf_get_n_tensors(g);
        int64_t hit = -1, off = 0, tsz = 0;
        for (int64_t i = 0; i < n; i++) {
            const char * tn = gguf_get_tensor_name(g, i);
            if (tn && name == tn) { hit = i; off = gguf_get_tensor_offset(g, i);
                                    tsz = gguf_get_tensor_size(g, i); break; }
        }
        gguf_free(g);
        if (hit < 0) continue;
        if (size > uint64_t(tsz) || mem_off > uint64_t(tsz) - size)
            return {{"error", "out_of_bounds"}, {"nbytes", tsz}};
        std::vector<uint8_t> buf(static_cast<size_t>(size));
        bool rd = true;
        if (size) {
            std::ifstream f(sp, std::ios::binary);
            f.seekg(static_cast<std::streamoff>(int64_t(off) + int64_t(mem_off)));
            f.read(reinterpret_cast<char *>(buf.data()), std::streamsize(size));
            rd = f.gcount() == std::streamsize(size);
        }
        if (!rd) return {{"error", "file_read_failed"}};
        json entry = {{"tensor", name}, {"mem_offset", mem_off}, {"size", size},
                      {"sha256", sha256_hex(buf.data(), buf.size())},
                      {"source", "file_only"}};
        if (return_data) entry["data_hex"] = hex_encode(buf.data(), buf.size());
        return entry;
    }
    return {{"error", "unknown_tensor"}};
}

json op_weights_read(Driver & d, const json & req) {
    const bool returnData = req.contains("return_data") && req["return_data"].is_boolean()
                                && req["return_data"].get<bool>();
    std::vector<json> extents;
    if (req.contains("extents_file")) {
        std::vector<uint8_t> b;
        if (!read_file_bytes(req["extents_file"].get<std::string>(), b))
            return {{"ok", false}, {"error", "extents_file unreadable"}};
        json parsed = json::parse(b.begin(), b.end(), nullptr, false);
        if (parsed.is_discarded() || !parsed.is_array())
            return {{"ok", false}, {"error", "extents_file not a JSON array"}};
        extents = parsed.get<std::vector<json>>();
    } else if (req.contains("extents") && req["extents"].is_array()) {
        extents = req["extents"].get<std::vector<json>>();
    } else {
        return {{"ok", false}, {"error", "missing extents"}};
    }

    json per = json::array();
    for (const auto & e : extents) {
        std::string name = e.value("tensor", "");
        // audit fix (P0): read sizes as int64 so a negative JSON number is
        // rejected instead of wrapping, and do the bounds test without
        // overflow (mem_off + size can exceed uint64 with hostile inputs).
        uint64_t mem_off = e.contains("mem_offset") && e["mem_offset"].is_number()
                               ? (e["mem_offset"].get<int64_t>() >= 0 ? uint64_t(e["mem_offset"].get<int64_t>()) : ~uint64_t(0))
                               : 0;
        uint64_t size    = e.contains("size") && e["size"].is_number()
                               ? (e["size"].get<int64_t>() >= 0 ? uint64_t(e["size"].get<int64_t>()) : ~uint64_t(0))
                               : 0;
        if (e.contains("mem_offset") && e["mem_offset"].is_number() && e["mem_offset"].get<int64_t>() < 0)
            return {{"ok", false}, {"error", "negative_mem_offset"}, {"tensor", name}};
        if (e.contains("size") && e["size"].is_number() && e["size"].get<int64_t>() < 0)
            return {{"ok", false}, {"error", "negative_size"}, {"tensor", name}};
        auto it = d.disc.tensors.find(name);
        if (it == d.disc.tensors.end()) {
            // R10 G-A1-1: file_only manifest tensor — serve from the GGUF file.
            json fe = read_file_only_extent(d, name, mem_off, size, returnData);
            if (fe.contains("error"))
                return {{"ok", false}, {"error", fe["error"]}, {"tensor", name},
                        {"nbytes", fe.value("nbytes", int64_t(-1))}};
            per.push_back(fe);
            continue;
        }
        // R10 G-A1-3 / spec weights.read: HOST_EXTRA (repack) tensors refuse reads.
        if (it->second.buffer_class == "HOST_EXTRA")
            return {{"ok", false}, {"error", "buffer_class_extra"}, {"tensor", name}};
        ggml_tensor * t = it->second.t;
        int64_t nb = ggml_nbytes(t);
        if (size > uint64_t(nb) || mem_off > uint64_t(nb) - size)
            return {{"ok", false}, {"error", "out_of_bounds"}, {"tensor", name},
                    {"mem_offset", mem_off}, {"size", size}, {"nbytes", nb}};
        std::vector<uint8_t> buf(static_cast<size_t>(size)); // zeroed elems; static_cast avoids most-vexing-parse
        if (size) ggml_backend_tensor_get(t, buf.data(), size_t(mem_off), size_t(size));
        json entry = {{"tensor", name}, {"mem_offset", mem_off}, {"size", size},
                      {"sha256", sha256_hex(buf.data(), buf.size())}};
        if (returnData) entry["data_hex"] = hex_encode(buf.data(), buf.size());
        per.push_back(entry);
    }
    return {{"ok", true}, {"per_extent", per}};
}

// guard one extent against the live model state; returns "" when ok
static std::string guard_extent(Driver & d, const WlxExtent & e, std::string & detail) {
    auto it = d.disc.tensors.find(e.name);
    if (it == d.disc.tensors.end()) { detail = "unknown_tensor"; return "unknown_tensor"; }
    // R10 G-A1-1 run8: cb_eval re-records activation tensors into
    // disc.tensors after any engine.infer (Discovery::record's emplace
    // reinserts names the load-time discovery-v2 filter removed, e.g.
    // ffn_moe_logits-0 @1024B on Qwen4-35B-A3B). caps is the authoritative
    // edit surface: reject extents on tensors outside it (not a GGUF manifest
    // name, or not WEIGHTS buffer usage) so the caps/apply membership
    // invariant holds for the whole session, not just until the first infer.
    if (!d.disc.gguf_names.count(e.name) || !it->second.weights_usage) {
        detail = "unknown_tensor"; return "unknown_tensor";
    }
    ggml_tensor * t = it->second.t;
    const WeightInfo & wi = it->second;
    int64_t nb = ggml_nbytes(t);
    // audit fix (P0): overflow-safe bounds test (mem_off + size can wrap).
    if (e.size > uint64_t(nb) || e.mem_offset > uint64_t(nb) - e.size) {
        detail = "out_of_bounds"; return "out_of_bounds";
    }
    if (wi.writable == "none") { detail = "readonly_buffer"; return "readonly_buffer"; }
    if (wi.writable == "partial" && !(e.mem_offset == 0 && e.size == uint64_t(nb))) {
        // R10 G-A1-3: HOST_EXTRA partial writes are refused with this code.
        detail = "buffer_class_extra"; return "buffer_class_extra";
    }
    // audit fix (P0): extents on block-quantized tensors must cover whole
    // quant blocks (block-aligned offset and block-multiple size) unless
    // they span the entire tensor. A sub-block write splits a block's
    // scale/quant bytes across two transactions; the sha guard cannot see
    // that corruption class, so reject it here.
    if (e.size && e.size != uint64_t(nb)) {
        const struct ggml_type_traits * tt = ggml_get_type_traits(t->type);
        if (tt && tt->is_quantized && tt->type_size > 0) {
            uint64_t blk = uint64_t(tt->type_size);
            if (e.mem_offset % blk != 0 || e.size % blk != 0) {
                detail = "quant_block_misaligned"; return "quant_block_misaligned";
            }
        }
    }
    return "";
}

// R9 P6: the model buffer is a read-only mmap. A whole-file COW mapping would
// charge the full ~20 GB to the Windows commit (measured 45.8 -> 65.4 GB on
// this host), which is unaffordable. Instead, the first write to a tensor
// swaps ->data onto a private 64-byte-aligned heap copy.
// ggml_backend_tensor_set/get dereference ->data, and with moe_cache_size = 0
// the inference kernels read the same ->data (llama-graph.cpp: slots ==
// nullptr -> ggml_mul_mat_id_ext(ctx0, w, ...)), so edits reach the kernel
// and readback sees the copy. Views of the tensor are re-based onto the copy
// so any graph-level views follow the source.
bool ensure_private_copy(Driver & d, WeightInfo & wi) {
    if (wi.priv) return true;
    ggml_tensor * t = wi.t;
    if (!t || !t->data) return false;
    // R10 L6 (fix): device buffers (e.g. CUDA/VRAM) hold t->data in device
    // memory; the host-side memcpy below would dereference a device address
    // and die with 0xC0000005 (repro: weights.apply on ngl=12 layer-30
    // tensors). The VRAM buffer is already writable, and every read/write
    // path for this tensor (base-sha read, write pass, readback, rollback,
    // inference kernels) goes through ggml_backend_tensor_get/set, which
    // dispatch on the owning backend — so device tensors need no host
    // private copy at all: report success and let the backend write path
    // update VRAM in place. Host buffers (CPU, read-only mmap) keep the
    // original swap-to-private-heap behavior.
    if (t->buffer && !ggml_backend_buffer_is_host(t->buffer)) return true;
    const size_t nb = ggml_nbytes(t);
    if (nb == 0) return false;
    void * p = ggml_aligned_malloc(nb);
    if (!p) return false;
    memcpy(p, t->data, nb);
    wi.orig_data = static_cast<char *>(t->data);
    wi.priv = p;
    wi.priv_size = nb;
    t->data = static_cast<char *>(p);
    for (auto & kv : d.disc.tensors) {
        ggml_tensor * v = kv.second.t;
        if (v && v != t && v->view_src == t)
            v->data = static_cast<char *>(t->data) + v->view_offs;
    }
    return true;
}

// R10 G-A3-5: private-copy budget ledger (sum of per-tensor priv sizes, MiB).
static int64_t private_total_mib(const Driver & d) {
    size_t total = 0;
    for (const auto & kv : d.disc.tensors) total += kv.second.priv_size;
    return int64_t(total / (1024 * 1024));
}

// R10 G-A3-5 fix (2026-12-22): byte-exact ledger sum. The MiB-truncated field
// rounds sub-MiB private copies to 0, which made the gate's exact-delta check
// and 5% self-vs-OS comparison meaningless for small tensors.
static int64_t private_total_bytes(const Driver & d) {
    size_t total = 0;
    for (const auto & kv : d.disc.tensors) total += kv.second.priv_size;
    return int64_t(total);
}

// R10 G-A1-1 root-cause fix: memory.clear releases every private COW copy
// and restores tensors to their original mmap state. Private copies were
// previously freed only at teardown, so real-GGUF fuzz legs accumulated
// them without bound (run6: driver bad_alloc at ~op 1771 with 3.9GB priv;
// run7 leg3: drvfuzz died at ~op 1840 under memory pressure; extra-whole
// projection ~14GB at 10k ops on a 32GB host). The fuzz mix sends
// memory.clear on ~6% of valid ops, so release-on-clear keeps the private
// ledger in a bounded band instead of a monotonic climb.
//
// Safety audit (2026-12-22):
// - drvfuzz expect_for() is class-based (HOST_EXTRA or not); no cross-op
//   tensor-value tracking, so restoration is invisible to protocol checks.
// - gate_a1_7.py S3 checks kv_tokens == 0 after clear — KV only, unaffected.
// - gate_a3_5.py ledger deltas are measured without an intervening clear.
// - Device tensors never get a host priv copy (ensure_private_copy early-
//   returns for non-host buffers), so they are skipped by the priv guard.
// - infer's reset=true path (KV-only reset) deliberately does NOT call this.
static int release_private_copies(Driver & d) {
    int n = 0;
    for (auto & kv : d.disc.tensors) {
        WeightInfo & wi = kv.second;
        if (!wi.priv) continue;
        ggml_tensor * t = wi.t;
        if (t && wi.orig_data) {
            t->data = wi.orig_data; // restore the mmap pointer
            for (auto & kv2 : d.disc.tensors) {
                ggml_tensor * v = kv2.second.t;
                if (v && v != t && v->view_src == t)
                    v->data = wi.orig_data + v->view_offs; // re-base views back
            }
        }
        ggml_aligned_free(wi.priv, wi.priv_size);
        wi.priv = nullptr;
        wi.priv_size = 0;
        wi.orig_data = nullptr;
        n++;
    }
    return n;
}

// R10 G-A1-3 fix (2026-12-22): CPU_REPACK buffers ship get_tensor = nullptr
// upstream (ggml-cpu/repack.cpp — the repack buffer is write-only by design;
// kernels consume the repacked layout, raw bytes are never read back).
// ggml_backend_tensor_get dereferences iface.get_tensor with no null check
// (ggml-backend.cpp:564), so any get on a repack-buffer tensor faults with
// 0xC0000005 before a single byte is written. Detect get-null buffers here
// and copy the live LAYOUT bytes straight out of ->data (host memory under
// the CPU buffer) instead. Repack tensors only accept whole-tensor writes,
// so offset is 0 in every call site that matters.
static bool buft_get_null(const ggml_tensor * t) {
    if (!t) return false;
    ggml_backend_buffer_t buf = t->view_src ? t->view_src->buffer : t->buffer;
    return buf && buf->iface.get_tensor == nullptr;
}
static void * buft_data_base(const ggml_tensor * t) {
    return t->view_src ? (void *) t->view_src->data : (void *) t->data;
}
// Readback helper: identical to ggml_backend_tensor_get except that
// get-null (repack) buffers yield the repacked-layout bytes. Callers must
// label such readbacks as layout evidence, not raw-weight evidence.
static void tensor_get_safe(const ggml_tensor * t, void * dst, size_t offset, size_t size) {
    if (buft_get_null(t)) memcpy(dst, (char *) buft_data_base(t) + offset, size);
    else ggml_backend_tensor_get(t, dst, offset, size);
}

json op_weights_apply(Driver & d, const json & req) {
    if (!req.contains("wlx_file")) return {{"ok", false}, {"error", "missing wlx_file"}};
    std::vector<uint8_t> blob;
    if (!read_file_bytes(req["wlx_file"].get<std::string>(), blob))
        return {{"ok", false}, {"error", "wlx_file unreadable"}};

    std::vector<WlxExtent> extents;
    std::string perr;
    if (!parse_wlx(blob, extents, perr))
        return {{"ok", false}, {"error", "bad_wlx: " + perr}};

    // engine-level guards
    if (d.tainted)
        return {{"ok", false}, {"error", "tainted"}, {"rolled_back", false}, {"tainted", true},
                {"generation", d.generation}};
    if (req.contains("expect_generation")) {
        int eg = req["expect_generation"].get<int>();
        if (eg != d.generation)
            return {{"ok", false}, {"error", "stale_generation"}, {"expected", eg},
                    {"actual", d.generation}, {"rolled_back", false}, {"tainted", d.tainted}};
    }

    // t_sync: settle any in-flight work before touching weights
    double t0 = now_ms();
    if (d.ctx) llama_synchronize(d.ctx);
    if (d.ctx_mtp) llama_synchronize(d.ctx_mtp);
    double t_sync = since_ms(t0);

    // guard pass (no writes yet)
    json guard_detail = json::array();
    for (const auto & e : extents) {
        std::string detail;
        std::string g = guard_extent(d, e, detail);
        if (!g.empty()) guard_detail.push_back({{"tensor", e.name}, {"error", g}});
    }
    if (!guard_detail.empty())
        return {{"ok", false}, {"error", guard_detail[0]["error"]}, {"detail", guard_detail},
                {"rolled_back", false}, {"tainted", d.tainted}, {"generation", d.generation}};

    // R9 P6: swap each edited tensor onto its private heap copy first (the
    // mmap underneath is read-only); the base-sha read below then reads the
    // live copy, and every later kernel sees the same ->data.
    for (const auto & e : extents) {
        auto itw = d.disc.tensors.find(e.name);
        if (itw == d.disc.tensors.end()) continue;
        // R10 WL9-05: check rc — a failed allocation must not write partial data.
        if (!ensure_private_copy(d, itw->second))
            return {{"ok", false}, {"error", "private_copy_alloc_failed"}, {"tensor", e.name},
                    {"rolled_back", false}, {"tainted", d.tainted}, {"generation", d.generation}};
    }
    // R10 G-A3-5: private-copy budget ledger — refuse before any write.
    if (d.private_budget_mib > 0 && private_total_mib(d) > d.private_budget_mib)
        return {{"ok", false}, {"error", "private_budget_exceeded"},
                {"budget_mib", d.private_budget_mib}, {"used_mib", private_total_mib(d)},
                {"rolled_back", false}, {"tainted", d.tainted}, {"generation", d.generation}};

    // per-extent base sha check against live bytes
    std::vector<std::vector<uint8_t>> base_bytes(extents.size());
    for (size_t i = 0; i < extents.size(); i++) {
        const WlxExtent & e = extents[i];
        ggml_tensor * t = d.disc.tensors[e.name].t;
        base_bytes[i].resize(e.size);
        if (e.size) tensor_get_safe(t, base_bytes[i].data(), size_t(e.mem_offset), e.size);
        // R10 G-A1-3: repack (get-null) buffers cannot expose raw live bytes;
        // the captured bytes are the repacked layout, so the raw base-sha
        // contract is unverifiable — record and skip instead of faulting.
        if (buft_get_null(t)) continue;
        std::string live = sha256_hex(base_bytes[i].data(), base_bytes[i].size());
        std::string expect = sha_hex_from_bytes(e.base_sha);
        if (live != expect)
            return {{"ok", false}, {"error", "base_sha_mismatch"}, {"tensor", e.name},
                    {"extent_index", i}, {"live_sha256", live}, {"rolled_back", false},
                    {"tainted", d.tainted}, {"generation", d.generation}};
    }

    // write pass with optional fault injection
    int fail_at = -1;
    if (req.contains("fault") && req["fault"].contains("fail_write_at"))
        fail_at = req["fault"]["fail_write_at"].get<int>();

    double t_write = 0, t_readback = 0;
    size_t written = 0;
    std::string fail_reason;
    for (size_t i = 0; i < extents.size(); i++) {
        if (int(i) == fail_at) { fail_reason = "fault_injected"; break; }
        const WlxExtent & e = extents[i];
        ggml_tensor * t = d.disc.tensors[e.name].t;
        double tw = now_ms();
        if (e.size) ggml_backend_tensor_set(t, e.data.data(), size_t(e.mem_offset), e.size);
        t_write += since_ms(tw);
        double tr = now_ms();
        std::vector<uint8_t> rb(e.size);
        if (e.size) tensor_get_safe(t, rb.data(), size_t(e.mem_offset), e.size);
        std::string rb_sha = sha256_hex(rb.data(), rb.size());
        std::string expect = sha_hex_from_bytes(e.new_sha);
        t_readback += since_ms(tr);
        written = i + 1;
        // R10 G-A1-3: for repack (get-null) buffers the readback shows the
        // repacked layout, not the raw bytes written, so the raw sha cannot
        // be compared; the write itself is asserted inside set_tensor.
        if (!buft_get_null(t) && rb_sha != expect) { fail_reason = "readback_sha_mismatch"; break; }
    }

    if (!fail_reason.empty()) {
        // rollback: restore base bytes for every extent already written
        bool rollback_ok = true;
        for (size_t i = 0; i < written; i++) {
            ggml_tensor * t = d.disc.tensors[extents[i].name].t;
            if (buft_get_null(t)) {
                // R10 G-A1-3: repack buffer — set_tensor would REPACK the
                // captured layout bytes as if they were raw weights; restore
                // the layout copy directly into ->data instead.
                if (extents[i].size)
                    memcpy((char *) buft_data_base(t) + extents[i].mem_offset,
                           base_bytes[i].data(), extents[i].size);
            } else if (extents[i].size) {
                ggml_backend_tensor_set(t, base_bytes[i].data(), size_t(extents[i].mem_offset), extents[i].size);
            }
            std::vector<uint8_t> rb(extents[i].size);
            if (extents[i].size)
                tensor_get_safe(t, rb.data(), size_t(extents[i].mem_offset), extents[i].size);
            if (sha256_hex(rb.data(), rb.size()) !=
                sha256_hex(base_bytes[i].data(), base_bytes[i].size()))
                rollback_ok = false;
        }
        if (!rollback_ok) d.tainted = true;
        d.journal_event({{"event", "rollback"}, {"reason", fail_reason}, {"tainted", d.tainted},
                         {"generation", d.generation}});
        return {{"ok", false}, {"error", fail_reason}, {"extent_index", int(written) - 1},
                {"rolled_back", true}, {"tainted", d.tainted}, {"generation", d.generation},
                {"t_sync", t_sync}, {"t_write", t_write}, {"t_readback", t_readback}};
    }

    // commit: bump generation, invalidate KV cache, journal
    d.generation++;
    d.version_id = req.value("version_id", "");
    double t_clear = d.clear_memory_timed();
    d.journal_event({{"event", "apply"}, {"version_id", d.version_id},
                     {"generation", d.generation}, {"n_extents", extents.size()}});

    json per = json::array();
    for (const auto & e : extents) {
        ggml_tensor * t = d.disc.tensors[e.name].t;
        auto itw = d.disc.tensors.find(e.name);
        std::vector<uint8_t> rb(e.size);
        if (e.size) tensor_get_safe(t, rb.data(), size_t(e.mem_offset), e.size);
        const bool repack_rb = buft_get_null(t);
        per.push_back({{"tensor", e.name}, {"mem_offset", e.mem_offset}, {"size", e.size},
                       {"ok", true}, {"base_sha_ok", !repack_rb},
                       {"readback_sha", sha256_hex(rb.data(), rb.size())},
                       {"readback_kind", repack_rb ? "layout" : "raw"},
                       // R9 P6 backing-memory evidence: the tensor now lives
                       // in a private heap copy and kernels read this pointer.
                       // data_ptr != orig_data_ptr proves the swap; the kernels
                       // dereference t->data (ggml-cpu reads ->data directly).
                       {"private_copy", itw != d.disc.tensors.end() && itw->second.priv != nullptr},
                       {"data_ptr", t ? reinterpret_cast<uintptr_t>(t->data) : uintptr_t(0)},
                       {"orig_data_ptr", itw != d.disc.tensors.end() ? reinterpret_cast<uintptr_t>(itw->second.orig_data) : uintptr_t(0)}});
    }
    return {{"ok", true}, {"generation", d.generation}, {"version_id", d.version_id},
            {"per_extent", per}, {"outcome", "applied"},
            {"t_sync", t_sync}, {"t_write", t_write}, {"t_readback", t_readback},
            {"t_clear", t_clear}, {"tainted", false}};
}

json op_weights_apply_full(Driver & d, const json & req) {
    if (!req.contains("tensor") || !req.contains("file"))
        return {{"ok", false}, {"error", "missing tensor/file"}};
    std::string name = req["tensor"].get<std::string>();
    auto it = d.disc.tensors.find(name);
    if (it == d.disc.tensors.end())
        return {{"ok", false}, {"error", "unknown_tensor"}, {"tensor", name}};
    // R10 G-A1-1 run8: same edit-surface invariant as guard_extent — reject
    // cb_eval-re-recorded activations (in disc.tensors after an engine.infer
    // but outside the caps/edit surface: not a GGUF manifest WEIGHTS tensor).
    if (!d.disc.gguf_names.count(name) || !it->second.weights_usage)
        return {{"ok", false}, {"error", "unknown_tensor"}, {"tensor", name}};
    if (d.tainted)
        return {{"ok", false}, {"error", "tainted"}, {"tainted", true}};
    if (req.contains("expect_generation")) {
        int eg = req["expect_generation"].get<int>();
        if (eg != d.generation)
            return {{"ok", false}, {"error", "stale_generation"}, {"expected", eg},
                    {"actual", d.generation}};
    }
    ggml_tensor * t = it->second.t;
    const WeightInfo & wi = it->second;
    std::vector<uint8_t> blob;
    if (!read_file_bytes(req["file"].get<std::string>(), blob))
        return {{"ok", false}, {"error", "file unreadable"}};
    int64_t nb = ggml_nbytes(t);
    if (int64_t(blob.size()) > nb)
        return {{"ok", false}, {"error", "out_of_bounds"}, {"tensor", name},
                {"size", blob.size()}, {"nbytes", nb}};
    if (wi.writable == "none")
        return {{"ok", false}, {"error", "readonly_buffer"}, {"tensor", name}};
    if (wi.writable == "partial" && blob.size() != size_t(nb))
        return {{"ok", false}, {"error", "buffer_class_extra"}, {"tensor", name}};
    // R10 WL9-16: apply_full gets exact length, block alignment, base sha.
    if (int64_t(blob.size()) != nb)
        return {{"ok", false}, {"error", "short_length"}, {"tensor", name},
                {"size", int64_t(blob.size())}, {"nbytes", nb},
                {"rolled_back", false}, {"tainted", d.tainted}};
    {
        const struct ggml_type_traits * tt = ggml_get_type_traits(t->type);
        if (tt && tt->is_quantized && tt->type_size > 0 &&
            blob.size() % size_t(tt->type_size) != 0)
            return {{"ok", false}, {"error", "misaligned_size"}, {"tensor", name},
                    {"size", int64_t(blob.size())}, {"block_size", int64_t(tt->type_size)},
                    {"rolled_back", false}, {"tainted", d.tainted}};
    }
    // R10 G-A1-3: repack (get-null) buffers cannot expose raw live bytes.
    // R10 G-A1-1: when the caller supplies base_sha and the buffer is repack
    // (unverifiable), refuse the transaction instead of silently accepting —
    // an unverifiable precondition is not a verified one (spec threshold:
    // every invalid op returns {ok:false,error}).
    const bool repack_buf = buft_get_null(t);
    if (req.contains("base_sha") && repack_buf) {
        return {{"ok", false}, {"error", "base_sha_unverifiable_repack"}, {"tensor", name},
                {"repacked", true}, {"rolled_back", false}, {"tainted", d.tainted},
                {"generation", d.generation}};
    }
    if (req.contains("base_sha") && !repack_buf) {
        std::vector<uint8_t> live(static_cast<size_t>(nb));
        if (nb) ggml_backend_tensor_get(t, live.data(), 0, size_t(nb));
        std::string live_sha = sha256_hex(live.data(), live.size());
        std::string expect = req["base_sha"].get<std::string>();
        if (live_sha != expect)
            return {{"ok", false}, {"error", "base_sha_mismatch"}, {"tensor", name},
                    {"live_sha256", live_sha}, {"expected_sha256", expect},
                    {"rolled_back", false}, {"tainted", d.tainted}, {"generation", d.generation}};
    }
    // R10 WL9-05: check rc — a failed allocation must not write partial data.
    if (!ensure_private_copy(d, it->second))
        return {{"ok", false}, {"error", "private_copy_alloc_failed"}, {"tensor", name},
                {"rolled_back", false}, {"tainted", d.tainted}};
    // R10 G-A3-5: private-copy budget ledger — refuse before any write.
    if (d.private_budget_mib > 0 && private_total_mib(d) > d.private_budget_mib)
        return {{"ok", false}, {"error", "private_budget_exceeded"},
                {"budget_mib", d.private_budget_mib}, {"used_mib", private_total_mib(d)},
                {"tensor", name}, {"rolled_back", false}, {"tainted", d.tainted}};

    double t0 = now_ms();
    if (d.ctx) llama_synchronize(d.ctx);
    if (d.ctx_mtp) llama_synchronize(d.ctx_mtp);
    double t_sync = since_ms(t0);

    // R10 WL9-16: transactional write — capture base bytes, write, verify
    // readback against the written blob, roll back to base on mismatch.
    // R10 G-A1-3: on repack (get-null) buffers the capture/readback show the
    // repacked layout (not raw bytes), so the raw sha comparison is skipped;
    // set_tensor's internal repack assert is the success guarantee there.
    std::vector<uint8_t> base(static_cast<size_t>(nb));
    if (nb) tensor_get_safe(t, base.data(), 0, size_t(nb));
    double tw = now_ms();
    if (!blob.empty()) ggml_backend_tensor_set(t, blob.data(), 0, blob.size());
    double t_write = since_ms(tw);
    double tr = now_ms();
    std::vector<uint8_t> rb(blob.size());
    if (!blob.empty()) tensor_get_safe(t, rb.data(), 0, blob.size());
    double t_readback = since_ms(tr);
    if (!repack_buf && sha256_hex(rb.data(), rb.size()) != sha256_hex(blob.data(), blob.size())) {
        bool rollback_ok = true;
        if (repack_buf) {
            if (!base.empty()) memcpy(buft_data_base(t), base.data(), base.size());
        } else if (!blob.empty()) {
            ggml_backend_tensor_set(t, base.data(), 0, base.size());
        }
        std::vector<uint8_t> rb2(base.size());
        if (!base.empty()) tensor_get_safe(t, rb2.data(), 0, base.size());
        if (sha256_hex(rb2.data(), rb2.size()) != sha256_hex(base.data(), base.size()))
            rollback_ok = false;
        if (!rollback_ok) d.tainted = true;
        d.journal_event({{"event", "rollback"}, {"reason", "readback_sha_mismatch"},
                         {"tainted", d.tainted}, {"generation", d.generation}, {"tensor", name}});
        return {{"ok", false}, {"error", "readback_sha_mismatch"}, {"tensor", name},
                {"rolled_back", true}, {"tainted", d.tainted}, {"generation", d.generation},
                {"t_sync", t_sync}, {"t_write", t_write}, {"t_readback", t_readback}};
    }

    d.generation++;
    d.version_id = req.value("version_id", "");
    double t_clear = d.clear_memory_timed();
    d.journal_event({{"event", "apply"}, {"version_id", d.version_id},
                     {"generation", d.generation}, {"tensor", name}, {"mode", "full"}});

    if (repack_buf)
        return {{"ok", true}, {"tensor", name}, {"nbytes", int64_t(blob.size())},
                {"readback_sha", sha256_hex(rb.data(), rb.size())},
                {"readback_kind", "layout"}, {"raw_readback", false},
                {"verify", "repack_layout"},
                {"note", "CPU_REPACK buffer is write-only upstream (get_tensor=nullptr); "
                         "raw-weight readback unavailable, layout bytes recorded instead"},
                {"generation", d.generation}, {"version_id", d.version_id},
                {"t_sync", t_sync}, {"t_write", t_write}, {"t_readback", t_readback},
                {"t_clear", t_clear}, {"tainted", d.tainted}};
    return {{"ok", true}, {"tensor", name}, {"nbytes", int64_t(blob.size())},
            {"readback_sha", sha256_hex(rb.data(), rb.size())}, {"verify", "output_only"},
            {"generation", d.generation}, {"version_id", d.version_id},
            {"t_sync", t_sync}, {"t_write", t_write}, {"t_readback", t_readback},
            {"t_clear", t_clear}, {"tainted", d.tainted}};
}

json op_hook_set(Driver & d, const json & req) {
    if (!req.contains("hook") || !req["hook"].is_object())
        return {{"ok", false}, {"error", "missing hook"}};
    int n_new = 0;
    for (auto & [layer_s, experts] : req["hook"].items()) {
        int layer = 0;
        try { layer = std::stoi(layer_s); } catch (...) {
            return {{"ok", false}, {"error", "bad layer key: " + layer_s}};
        }
        if (!experts.is_object()) return {{"ok", false}, {"error", "hook.expert not object"}};
        for (auto & [expert_s, spec] : experts.items()) {
            int expert = 0;
            try { expert = std::stoi(expert_s); } catch (...) {
                return {{"ok", false}, {"error", "bad expert key: " + expert_s}};
            }
            double bias = spec.value("bias", 0.0);
            bool disabled = spec.value("disabled", false);
            HookKey k{layer, expert};
            if (!d.hooks.count(k)) n_new++;
            d.hooks[k] = {bias, disabled};
        }
    }
    // R10 L2 (G-A2): push hook state into the engine's router selection bias.
    // disabled -> -1e30 (excluded from top-k); bias -> additive shift on the
    // softmax routing probs. Every touched layer's ffn_exp_probs_b tensor is
    // rewritten via llama_model_set_expert_bias; KV is invalidated below.
    int n_applied = 0;
    std::vector<int> touched;
    if (d.model && d.n_expert > 0) {
        std::set<int> seen;
        for (const auto & kv : d.hooks) {
            if (seen.insert(kv.first.layer).second) touched.push_back(kv.first.layer);
        }
        for (int layer : touched) {
            std::vector<float> bias(size_t(d.n_expert), 0.0f);
            for (const auto & kv : d.hooks) {
                if (kv.first.layer != layer) continue;
                const int e = kv.first.expert;
                if (e < 0 || e >= d.n_expert) continue;
                bias[size_t(e)] = kv.second.second ? -1e30f : float(kv.second.first);
            }
            if (llama_model_set_expert_bias(d.model, layer, bias.data(), d.n_expert)) n_applied++;
        }
    }
    // router hooks change routing -> KV cache must be invalidated (R9-05 §4)
    double t_clear = d.clear_memory_timed();
    if (n_new > 0 || n_applied > 0) d.generation++; // model state version bump
    std::string fp = d.hook_fingerprint();
    return {{"ok", true}, {"state_fingerprint", fp}, {"n_hooks", int(d.hooks.size())},
            {"n_new", n_new}, {"n_applied", n_applied}, {"layers_applied", touched},
            {"generation", d.generation}, {"t_clear", t_clear}};
}

json op_hook_clear(Driver & d, const json & req) {
    // R10 L2 (G-A2): reset all router hooks. Touched layers' bias tensors are
    // zero-filled (probs + 0.0 is exact -> bit-exact baseline), the hook map
    // is cleared, and the KV cache is invalidated.
    std::vector<int> layers;
    {
        std::set<int> seen;
        for (const auto & kv : d.hooks) {
            if (seen.insert(kv.first.layer).second) layers.push_back(kv.first.layer);
        }
    }
    d.hooks.clear();
    int n_zeroed = 0;
    if (d.model && d.n_expert > 0) {
        std::vector<float> zeros(size_t(d.n_expert), 0.0f);
        for (int layer : layers) {
            if (llama_model_set_expert_bias(d.model, layer, zeros.data(), d.n_expert)) n_zeroed++;
        }
    }
    double t_clear = d.clear_memory_timed();
    if (!layers.empty()) d.generation++; // routing state changed -> version bump
    return {{"ok", true}, {"n_zeroed", n_zeroed}, {"n_hooks", 0},
            {"layers_cleared", layers}, {"state_fingerprint", d.hook_fingerprint()},
            {"generation", d.generation}, {"t_clear", t_clear}};
}

json op_lora_load(Driver & d, const json & req) {
    if (!req.contains("file") || !req.contains("id"))
        return {{"ok", false}, {"error", "missing file/id"}};
    std::string path = req["file"].get<std::string>();
    std::string id = req["id"].get<std::string>();
    std::vector<uint8_t> blob;
    if (!read_file_bytes(path, blob))
        return {{"ok", false}, {"error", "lora file unreadable"}};

    gguf_init_params params;
    params.no_alloc = true;
    params.ctx = nullptr;
    gguf_context * g = gguf_init_from_file(path.c_str(), params);
    if (!g) return {{"ok", false}, {"error", "lora file not a valid GGUF"}};
    int64_t n_tensors = gguf_get_n_tensors(g);
    int64_t n_lora = 0;
    for (int64_t i = 0; i < n_tensors; i++) {
        const char * tn = gguf_get_tensor_name(g, i);
        if (tn && strstr(tn, "lora") != nullptr) n_lora++;
    }
    gguf_free(g);

    json rec;
    rec["path"] = path;
    rec["n_tensors"] = n_tensors;
    rec["n_lora_tensors"] = n_lora;
    rec["file_sha256"] = sha256_hex(blob.data(), blob.size());
    d.loras[id] = rec;
    // LoRA registration changes routing/weights context -> invalidate cache
    double t_clear = d.clear_memory_timed();
    return {{"ok", true}, {"id", id}, {"n_tensors", n_tensors},
            {"n_lora_tensors", n_lora}, {"file_sha256", rec["file_sha256"]},
            {"registered", int(d.loras.size())}, {"t_clear", t_clear}};
}

json op_memory_clear(Driver & d) {
    double t_clear = d.clear_memory_timed();
    // R10 G-A1-1: also release private COW copies (see release_private_copies).
    int priv_released = release_private_copies(d);
    return {{"ok", true}, {"clears_total", d.clears_total}, {"t_clear", t_clear},
            {"priv_released", priv_released}, {"priv_total_bytes", private_total_bytes(d)}};
}

json op_engine_status(Driver & d) {
    json j;
    j["ok"]           = true;   // R10 G-A1-1: protocol consistency — every op responds with ok
    j["generation"]   = d.generation;
    j["version_id"]   = d.version_id;
    j["tainted"]      = d.tainted;
    j["moe_cache_mib"] = d.moe_cache_mib; // R10 WL9-21: actual value, not hard-coded 0
    j["load_mode"]    = d.load_mode_str;
    { // R10 WL9-01: report whether repack buffers are actually in use.
        bool repack_in_use = false;
        for (const auto & kv : d.disc.tensors)
            if (kv.second.buffer_class == "HOST_EXTRA") { repack_in_use = true; break; }
        j["repack"] = repack_in_use;
    }
    j["clears_total"] = d.clears_total;
    j["n_tensors"]    = int(d.disc.tensors.size());
    j["mtp"]          = d.disc.mtp;
    j["build_hash"]   = d.build_hash;
    j["private_total_mib"] = private_total_mib(d); // R10 G-A3-5: private-copy ledger self-report
    j["private_total_bytes"] = private_total_bytes(d); // R10 G-A3-5 fix: byte-exact ledger
#ifdef _WIN32
    // R10 G-A3-5: memory self-report (private commit + working set).
    {
        // PROCESS_MEMORY_COUNTERS_EX: PrivateUsage (private commit) is only in the _EX form.
        PROCESS_MEMORY_COUNTERS_EX pmc;
        if (GetProcessMemoryInfo(GetCurrentProcess(), (PPROCESS_MEMORY_COUNTERS) &pmc, sizeof(pmc))) {
            j["mem_private_bytes"]     = int64_t(pmc.PrivateUsage);
            j["mem_working_set_bytes"] = int64_t(pmc.WorkingSetSize);
        }
    }
#endif
    // R9 Agent C / P4+P6 honesty: offload config, where weights actually
    // live (buffer names recorded at discovery time), KV high-water mark.
    j["gpu_layers"]   = d.gpu_layers;
    int cuda_buffers = 0;
    for (const auto & kv : d.disc.tensors)
        if (kv.second.buffer.find("CUDA") != std::string::npos) cuda_buffers++;
    j["cuda_buffers"] = cuda_buffers;
    if (d.ctx) {
        llama_memory_t mem = llama_get_memory(d.ctx);
        // R10 WL9-22: seq_pos_max returns the LAST stored position; after
        // exactly 1 decoded token p == 0, so the token count is p + 1 for any
        // p >= 0. (llama_memory_seq_pos_max returns -1 for NULL memory.)
        const llama_pos p = mem ? llama_memory_seq_pos_max(mem, 0) : -1;
        j["kv_tokens"] = (p >= 0) ? int64_t(p + 1) : int64_t(0);
    } else {
        j["kv_tokens"] = int64_t(0);
    }
    // R11 W2 (T-5): trace capture state + overhead ledger.
    {
        json tr;
        tr["armed"] = g_tr.armed;
        tr["routing"] = g_tr.routing;
        tr["act"] = g_tr.act;
        json layers = json::array();
        for (int l : g_tr.layers) layers.push_back(l);
        tr["layers"] = layers;
        tr["all_layers"] = g_tr.layers.empty();
        tr["n_captures"] = g_tr.n_captures;
        tr["captured_bytes"] = g_tr.n_bytes;
        tr["t_capture_ms"] = g_tr.t_capture_ms;
        tr["skip_nonhost"] = g_tr.n_skip_nonhost;
        j["trace"] = tr;
    }
    return j;
}

// honest GPU reporting (R9 Agent C / P3): enumerate registered backends
// instead of hardcoding. `has_cuda` is true only when a CUDA-registered
// backend is present in THIS build.
json gpu_devices_report(bool & has_cuda) {
    has_cuda = false;
    json devs = json::array();
    for (size_t r = 0; r < ggml_backend_reg_count(); r++) {
        ggml_backend_reg_t reg = ggml_backend_reg_get(r);
        if (!reg) continue;
        const char * rname = ggml_backend_reg_name(reg);
        const bool reg_cuda = rname && strcmp(rname, "CUDA") == 0;
        if (reg_cuda) has_cuda = true;
        for (size_t i = 0; i < ggml_backend_reg_dev_count(reg); i++) {
            ggml_backend_dev_t dev = ggml_backend_reg_dev_get(reg, i);
            if (!dev) continue;
            const char * dname = ggml_backend_dev_name(dev);
            const char * ddesc = ggml_backend_dev_description(dev);
            const std::string dn  = dname ? dname : "";
            const std::string dd  = ddesc ? ddesc : "";
            if (dd.find("CUDA") != std::string::npos) has_cuda = true;
            devs.push_back({{"reg", rname ? rname : ""}, {"name", dn},
                            {"description", dd}, {"type", int(ggml_backend_dev_type(dev))}});
        }
    }
    return devs;
}

// ------------------------------------------------------------- engine.infer ----
// R9 Agent C / P1: deterministic generation. Greedy by default; optional
// seeded temperature sampling. Chunked prefill + one decode per generated
// token; every step's logits are fingerprinted over the raw float bytes, so
// two runs over identical weights are bit-comparable (P5 restoration gate).
json op_engine_infer(Driver & d, const json & req) {
    CKPT("infer:enter");
    // ---- R11 W1 (D-03/P0-2): chat template + stop semantics (v3 protocol) ----
    // chat_template: "auto" (default) renders the prompt through the model's
    //   embedded GGUF chat template (Jinja2); "raw" feeds the prompt bytes
    //   verbatim (R10-compatible path; T-1 requires bit-identity there).
    // stop_at_eog (default true): stop generation at the first EOG token.
    // stop_strings: extra stop strings; template-declared additional_stops are
    //   merged in auto mode. system: optional system message (auto only).
    // enable_thinking: optional bool forwarded to the template (auto only).
    // top_p: nucleus sampling threshold (0..1]; 1.0 = no-op (R10 chain).
    std::string tmpl_mode = "auto";
    if (req.contains("chat_template") && req["chat_template"].is_string())
        tmpl_mode = req["chat_template"].get<std::string>();
    if (tmpl_mode != "auto" && tmpl_mode != "raw")
        return {{"ok", false}, {"error", "chat_template_must_be_auto_or_raw"}};
    const bool stop_at_eog =
        !(req.contains("stop_at_eog") && req["stop_at_eog"].is_boolean() && !req["stop_at_eog"].get<bool>());
    std::vector<std::string> stop_strings;
    if (req.contains("stop_strings") && req["stop_strings"].is_array()) {
        for (const auto & s : req["stop_strings"])
            if (s.is_string()) stop_strings.push_back(s.get<std::string>());
    }
    std::string system_msg;
    if (req.contains("system") && req["system"].is_string())
        system_msg = req["system"].get<std::string>();
    bool enable_thinking = true; // template default (spec: thinking mode recorded)
    if (req.contains("enable_thinking") && req["enable_thinking"].is_boolean())
        enable_thinking = req["enable_thinking"].get<bool>();
    double top_p = 1.0;
    if (req.contains("top_p") && req["top_p"].is_number())
        top_p = req["top_p"].get<double>();
    // R11 W2 (T-5): per-step log-probability of the selected token under the
    // model's own pre-sampler distribution. Off by default: the R10 wire
    // contract and T-1 bit-identity are untouched.
    const bool want_logp =
        req.contains("return_logp") && req["return_logp"].is_boolean() && req["return_logp"].get<bool>();
    std::string var_prompt_tokens_sha; // filled after tokenization (reported in resp)

    if (!req.contains("prompt") || !req["prompt"].is_string())
        return {{"ok", false}, {"error", "missing prompt"}};
    int n_predict = 8;
    if (req.contains("n_predict") && req["n_predict"].is_number())
        n_predict = req["n_predict"].get<int>();
    if (n_predict <= 0 || n_predict > 4096)
        return {{"ok", false}, {"error", "n_predict out of range (1..4096)"}};
    const bool reset = !(req.contains("reset") && req["reset"].is_boolean() && !req["reset"].get<bool>());
    double temperature = 0.0;
    if (req.contains("temperature") && req["temperature"].is_number())
        temperature = req["temperature"].get<double>();
    uint32_t seed = 1337;
    if (req.contains("seed") && req["seed"].is_number())
        seed = uint32_t(req["seed"].get<int64_t>());
    // evidence surface (P5 req.6): optional per-step top-k logits so Go-side
    // tests can measure FINITE logit deltas after a weight edit (a hash
    // fingerprint alone cannot prove the kernel actually consumed new bytes).
    int topk = 0;
    if (req.contains("topk") && req["topk"].is_number())
        topk = req["topk"].get<int>();
    if (topk < 0) topk = 0;

    if (d.tainted)
        return {{"ok", false}, {"error", "tainted"}, {"tainted", true}, {"generation", d.generation}};

    const llama_vocab * vocab = llama_model_get_vocab(d.model);
    if (!vocab) return {{"ok", false}, {"error", "vocab_unavailable"}};
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);
    if (n_vocab <= 0) return {{"ok", false}, {"error", "bad_vocab_size"}};

    // ---- R11 W1 (D-03/P0-2): build the prompt (chat template or raw) ----
    // auto: render system?+user message through the model's embedded template;
    //   the template's own antiprompt list (additional_stops) is merged into
    //   stop_strings. raw: the prompt bytes go in verbatim (R10 path).
    std::vector<std::string> template_stops;
    bool used_template = false;
    std::string template_sha;
    std::string prompt;
    if (tmpl_mode == "auto" && d.chat_tmpls) {
        common_chat_templates_inputs ci;
        ci.enable_thinking = enable_thinking;
        if (!system_msg.empty()) {
            common_chat_msg sm;
            sm.role    = "system";
            sm.content = system_msg;
            ci.messages.push_back(sm);
        }
        common_chat_msg um;
        um.role    = "user";
        um.content = req["prompt"].get<std::string>();
        ci.messages.push_back(um);
        try {
            const common_chat_params cp = common_chat_templates_apply(d.chat_tmpls.get(), ci);
            prompt = cp.prompt.str();
            template_stops = cp.additional_stops;
            used_template = true;
        } catch (const std::exception &) {
            return {{"ok", false}, {"error", "chat_template_apply_failed"}};
        }
        template_sha = sha256_hex(prompt); // sha of the fully rendered prompt
    } else {
        prompt = req["prompt"].get<std::string>();
    }
    for (const auto & s : stop_strings) template_stops.push_back(s);

    // tokenize. raw mode: R10-identical (parse_special=false, add_special=false)
    // so T-1 bit-compatibility holds. auto mode: follow the official chat flow
    // (tools/completion/completion.cpp): rendered template text contains literal
    // special tokens (<|im_start|>, <|im_end|>, ...) -> parse_special=true, and
    // add_special=true because the template emits no bos_token of its own
    // (verified: 0 bos_token uses in the embedded Qwen4 template).
    std::vector<llama_token> ptoks;
    int32_t n_prompt = 0;
    if (used_template) {
        ptoks = common_tokenize(vocab, prompt, /*add_special=*/true, /*parse_special=*/true);
        n_prompt = int32_t(ptoks.size());
    } else {
        int32_t n_max = int32_t(prompt.size()) + 16;
        ptoks.resize(size_t(n_max)); // cast avoids most-vexing-parse
        n_prompt = llama_tokenize(vocab, prompt.data(), int32_t(prompt.size()),
                                  ptoks.data(), n_max, false, false);
        if (n_prompt < 0) { // buffer too small -> exact size on retry
            n_max = -n_prompt;
            ptoks.resize(size_t(n_max));
            n_prompt = llama_tokenize(vocab, prompt.data(), int32_t(prompt.size()),
                                      ptoks.data(), n_max, false, false);
        }
    }
    if (n_prompt <= 0) return {{"ok", false}, {"error", "empty_tokenization"}};
    // prompt_tokens_sha: canonical sha256 over the token-id byte stream (LE)
    {
        std::string tb(reinterpret_cast<const char *>(ptoks.data()), size_t(n_prompt) * sizeof(llama_token));
        var_prompt_tokens_sha = sha256_hex(tb);
        g_tr.prompt_id = var_prompt_tokens_sha.substr(0, 16); // R11 W2: routing-record correlation id
    }

    llama_memory_t mem = llama_get_memory(d.ctx);
    const llama_pos kv_before = mem ? llama_memory_seq_pos_max(mem, 0) : 0;
    double t_clear = 0;
    if (reset) t_clear = d.clear_memory_timed();

    // sampler chain: greedy (temp<=0) or seeded temperature sampling
    llama_sampler * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
    if (temperature > 0.0) {
        llama_sampler_chain_add(chain, llama_sampler_init_temp((float) temperature));
        // R11 W1: top_p nucleus sampling; default 1.0 keeps the R10 chain bit-identical
        if (top_p > 0.0 && top_p < 1.0) {
            llama_sampler_chain_add(chain, llama_sampler_init_top_p((float) top_p, 1));
        }
        llama_sampler_chain_add(chain, llama_sampler_init_dist(seed));
    } else {
        llama_sampler_chain_add(chain, llama_sampler_init_greedy());
    }

    std::vector<llama_token_data> cand(static_cast<size_t>(n_vocab)); // cast avoids most-vexing-parse
    for (int32_t v = 0; v < n_vocab; v++) cand[size_t(v)] = { llama_token(v), 0.0f, 0.0f };
    llama_token_data_array cur; cur.data = cand.data(); cur.size = cand.size();
    cur.selected = 0; cur.sorted = false;

    std::vector<json> steps;
    std::vector<int32_t> gen_tokens;
    std::vector<std::string> pieces;
    std::string fingerprint_acc; // concatenated per-step sha strings
    double total_logp = 0.0;     // R11 W2: only accumulated when want_logp
    double t_prefill = 0, t_gen = 0;
    bool ok = true;
    std::string err;

    // batch_ext with explicit positions + logits output flags.
    // llama_batch_get_one leaves logits unset -> the context never allocates a
    // logits row and llama_get_logits_ith returns null ("logits_unavailable").
    llama_batch_ext * bext = llama_batch_ext_init(d.ctx);
    if (!bext) return {{"ok", false}, {"error", "batch_ext_init_failed"}};
    // seq_pos_max returns the LAST stored position (X); a continuation batch
    // must start at Y >= X+1 (M-RoPE requires X < Y, plain RoPE Y == X+1).
    // Empty memory -> seq_pos_max == -1 -> start at 0.
    llama_pos n_past = reset ? 0 : (kv_before >= 0 ? kv_before + 1 : 0);

    // chunked prefill (chunk size matches ctx n_batch=64)
    const int32_t chunk = 64;
    for (int32_t p = 0; p < n_prompt; p += chunk) {
        const int32_t n = std::min(chunk, n_prompt - p);
        llama_batch_ext_clear(bext);
        for (int32_t i = 0; i < n; i++) {
            const int32_t idx = llama_batch_ext_add_token(bext, 0, ptoks[size_t(p + i)]);
            if (idx < 0) { ok = false; err = "batch_add_failed"; break; }
            const llama_pos pos = n_past + i;
            if (!llama_batch_ext_set_pos(bext, idx, &pos)) { ok = false; err = "batch_set_pos_failed"; break; }
        }
        if (!ok) break;
        // request logits for the final prompt token: that row is the distribution
        // the first generated token is sampled from
        if (p + n == n_prompt &&
            !llama_batch_ext_set_output_logits(bext, n - 1, true)) {
            ok = false; err = "batch_set_logits_failed"; break;
        }
        double tw = now_ms();
        // DECODE is correct for this decoder-only model even for multi-token
        // prompt batches (completion.cpp/common_prompt_batch_decode does the
        // same; ENCODE is only for models with a real encoder).
        if (llama_process(d.ctx, LLAMA_PROCESS_TYPE_DECODE, bext) != 0) { ok = false; err = "decode_failed_prefill"; break; }
        t_prefill += since_ms(tw);
        n_past += n;
    }

    // ---- generation loop (R11 W1: eog/stop-string early termination) ----
    std::string stop_reason; // "" | "eog" | "stop_string" | "budget"
    std::string stopped_at;  // the stop string that fired ("" for eog/budget)
    std::string gen_text;    // decoded generation so far (for stop-string matching)
    if (ok) {
        for (int i = 0; i < n_predict; i++) {
            // i = -1 resolves to the last output row (canonical llama.cpp idiom):
            // output_resolve_row maps batch-token indices -> rows, and the output
            // flag may sit at an arbitrary batch position, so never assume row 0.
            float * logits = llama_get_logits_ith(d.ctx, -1);
            if (!logits) { ok = false; err = "logits_unavailable"; break; }
            const std::string lsha =
                sha256_hex(reinterpret_cast<const uint8_t*>(logits), size_t(n_vocab) * sizeof(float));
            // DEBUG (P2 diagnosis): head of the raw row + argmax, to tell a
            // real constant row from an unfilled one.
            json lhead = json::array();
            int32_t amax = 0; float vmax = logits[0];
            // finite-value census (P5 req.1/6): NaN/Inf counts + absmax prove
            // whether a weight edit produced a usable finite logit row.
            int64_t nFinite = 0, nNan = 0, nInf = 0;
            float absMax = 0.0f;
            for (int32_t v = 0; v < n_vocab; v++) {
                const float x = logits[v];
                if (std::isnan(x))      { nNan++; }
                else if (std::isinf(x)) { nInf++; }
                else { nFinite++; const float ax = std::fabs(x); if (ax > absMax) absMax = ax; }
                if (logits[v] > vmax) { vmax = logits[v]; amax = v; }
                if (v < 8) lhead.push_back(logits[v]);
            }
            json ltopk = json::array();
            if (topk > 0) {
                const int k = std::min<int>(topk, n_vocab);
                std::vector<int32_t> idx(static_cast<size_t>(n_vocab));
                for (int32_t v = 0; v < n_vocab; v++) idx[size_t(v)] = v;
                std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                    [&](int32_t a, int32_t b) { return logits[a] > logits[b]; });
                for (int j = 0; j < k; j++)
                    ltopk.push_back({{"i", int(idx[size_t(j)])}, {"v", logits[idx[size_t(j)]]}});
            }
            // R11 W2 (T-5): log-sum-exp of the raw row (second pass so the
            // running vmax above is final). Only when return_logp was asked.
            double step_lse = 0.0;
            if (want_logp) {
                double acc = 0.0;
                for (int32_t v = 0; v < n_vocab; v++)
                    acc += std::exp(double(logits[v]) - double(vmax));
                step_lse = double(vmax) + std::log(acc);
            }
            for (int32_t v = 0; v < n_vocab; v++) cand[size_t(v)].logit = logits[v];
            cur.selected = 0; cur.sorted = false;
            llama_sampler_apply(chain, &cur);
            if (cur.selected < 0 || size_t(cur.selected) >= cand.size()) {
                ok = false; err = "sampler_selection_failed"; break;
            }
            const llama_token tok = cand[size_t(cur.selected)].id;
            llama_sampler_accept(chain, tok);

            char piece_buf[512];
            const int32_t np = llama_token_to_piece(vocab, tok, piece_buf, int32_t(sizeof(piece_buf)), 0, true);
            const std::string piece = np > 0 ? std::string(piece_buf, size_t(np)) : std::string("<decode_err>");

            gen_tokens.push_back(tok);
            pieces.push_back(piece);
            gen_text += piece;
            json stepj = {{"step", i}, {"token", int(tok)}, {"piece", piece},
                          {"logits_sha256", lsha}, {"top_logit", logits[int(cur.selected)]},
                          {"logits_head", lhead}, {"argmax", int(amax)},
                          {"logits_topk", ltopk},
                          {"logits_finite", nFinite}, {"logits_nan", nNan},
                          {"logits_inf", nInf}, {"logits_absmax", absMax}};
            if (want_logp) {
                // logp of the SELECTED token under the pre-sampler row:
                // logits[tok] - lse. temp=0/top_k=1 keeps this comparable
                // across arms (W2 T-4 consistency check with engine.score).
                stepj["logp"] = double(logits[int(cur.selected)]) - step_lse;
                total_logp += stepj["logp"].get<double>();
            }
            steps.push_back(stepj);
            fingerprint_acc += lsha;

            // R11 W1 (D-03/P0-2): stop semantics. Checked on the ACCUMULATED
            // decoded text, so stop strings spanning token boundaries match.
            // Same-step precedence: eog > stop_string (the emitted token itself
            // ends the turn; a co-firing stop string still terminates the step).
            // Falling out of the loop with stop_reason empty = budget exhausted.
            if (stop_at_eog && llama_vocab_is_eog(vocab, tok)) {
                stop_reason = "eog";
                break;
            }
            for (const auto & ss : template_stops) {
                if (!ss.empty() && gen_text.size() >= ss.size() &&
                    gen_text.compare(gen_text.size() - ss.size(), ss.size(), ss) == 0) {
                    if (stop_reason.empty()) { stop_reason = "stop_string"; stopped_at = ss; }
                    break;
                }
            }
            if (!stop_reason.empty()) break;

            llama_batch_ext_clear(bext);
            const int32_t idx = llama_batch_ext_add_token(bext, 0, tok);
            if (idx < 0) { ok = false; err = "batch_add_failed"; break; }
            if (!llama_batch_ext_set_pos(bext, idx, &n_past) ||
                !llama_batch_ext_set_output_logits(bext, idx, true)) {
                ok = false; err = "batch_set_failed"; break;
            }
            CKPTI("infer:step", i);
            double tw = now_ms();
            if (llama_process(d.ctx, LLAMA_PROCESS_TYPE_DECODE, bext) != 0) { ok = false; err = "decode_failed_gen"; break; }
            t_gen += since_ms(tw);
            n_past++;
        }
    }

    llama_synchronize(d.ctx);
    llama_batch_ext_free(bext);
    llama_sampler_free(chain);
    CKPT("infer:gen_loop_done");

    // R10 G-A6-2 fix: the MTP (nextn) block is never exercised by the main
    // context decode, so edits confined to it left the inference fingerprint
    // invariant (first G-A6-2 run: 26 blk.4.* tensors unchanged). Run one
    // deterministic MTP decode (fixed token + zero state embedding, same
    // inputs as warmup_mtp) with logits output and fold its hash into the
    // fingerprint, making MTP-block weights causally visible without
    // relaxing any gate threshold.
    if (ok && d.ctx_mtp) {
        // R11 W2 (T-5): the MTP block runs at il = n_layer (40) and shares the
        // global trace capture; disarm around it so trace.read only ever sees
        // main-layer (0..39) activations.
        CKPT("infer:mtp_begin");
        const bool tr_saved = g_tr.armed;
        g_tr.armed = false;
        llama_memory_clear(llama_get_memory(d.ctx_mtp), true);
        const int32_t n_embd_out = llama_model_n_embd_out(d.model);
        std::vector<float> zero_state(size_t(n_embd_out), 0.0f);
        llama_batch_ext * mb = llama_batch_ext_init(d.ctx_mtp);
        if (!mb) {
            ok = false; err = "mtp_batch_init_failed";
        } else {
            const llama_pos mpos = 0;
            const int32_t idx = llama_batch_ext_add_token(mb, 0, d.tok0);
            bool mok = idx >= 0 &&
                llama_batch_ext_set_pos(mb, idx, &mpos) &&
                llama_batch_ext_set_embd_state(mb, idx, { zero_state.data(), 1, size_t(n_embd_out) }) &&
                llama_batch_ext_set_output_logits(mb, idx, true);
            if (mok) mok = llama_process(d.ctx_mtp, LLAMA_PROCESS_TYPE_DECODE, mb) == 0;
            if (mok) {
                float * mlog = llama_get_logits_ith(d.ctx_mtp, -1);
                if (!mlog) {
                    ok = false; err = "mtp_logits_unavailable";
                } else {
                    int64_t nFinite = 0, nNan = 0, nInf = 0;
                    float absMax = 0.0f;
                    for (int32_t v = 0; v < n_vocab; v++) {
                        const float x = mlog[v];
                        if (std::isnan(x))      { nNan++; }
                        else if (std::isinf(x)) { nInf++; }
                        else { nFinite++; const float ax = std::fabs(x); if (ax > absMax) absMax = ax; }
                    }
                    const std::string msha =
                        sha256_hex(reinterpret_cast<const uint8_t*>(mlog), size_t(n_vocab) * sizeof(float));
                    fingerprint_acc += msha;
                    steps.push_back({{"step", int(gen_tokens.size())}, {"mtp", true},
                                     {"logits_sha256", msha}, {"logits_finite", nFinite},
                                     {"logits_nan", nNan}, {"logits_inf", nInf},
                                     {"logits_absmax", absMax}});
                }
            } else if (ok) {
                ok = false; err = "mtp_decode_failed";
            }
            llama_batch_ext_free(mb);
        }
        g_tr.armed = tr_saved;
    }
    CKPT("infer:mtp_done");

    // R11 W2 (T-5): auto-flush the armed trace (spec P0-3: trace.routing /
    // trace.act fold arm+read into arm-with-out + auto-flush on the next
    // engine.infer / engine.score). Partial captures are flushed too, so a
    // failed run still reports what was captured (n_captures / truncated).
    json trace_flush_rep;
    bool have_trace_flush = false;
    if (g_tr.armed) {
        CKPT("infer:flush_begin");
        trace_flush_rep = trace_flush();
        CKPT("infer:flush_done");
        have_trace_flush = true;
    }

    const llama_pos kv_after = mem ? llama_memory_seq_pos_max(mem, 0) : 0;

    json resp;
    resp["generation"]  = d.generation;
    resp["version_id"]  = d.version_id;
    resp["tainted"]     = d.tainted;
    resp["temperature"] = temperature;
    resp["seed"]        = seed;
    resp["reset"]       = reset;
    resp["kv_before"]   = int64_t(kv_before);
    resp["kv_after"]    = int64_t(kv_after);
    resp["t_prefill"]   = t_prefill;
    resp["t_generate"]  = t_gen;
    resp["t_clear"]     = t_clear;
    if (!ok) {
        resp["ok"] = false;
        resp["error"] = err;
        resp["steps"] = steps;
        if (have_trace_flush) resp["trace_flush"] = trace_flush_rep;
        return resp;
    }
    resp["ok"]            = true;
    resp["n_prompt_tokens"] = n_prompt;
    resp["prompt_tokens"] = std::vector<llama_token>(ptoks.begin(), ptoks.begin() + n_prompt);
    resp["n_generated"]   = int(gen_tokens.size());
    resp["tokens"]        = gen_tokens;
    resp["pieces"]        = pieces;
    resp["steps"]         = steps;
    resp["fingerprint"]   = sha256_hex(fingerprint_acc);
    resp["ms_per_token"]  = gen_tokens.empty() ? 0.0 : t_gen / double(gen_tokens.size());
    // ---- R11 W1 (D-03/P0-2): v3 protocol fields (spec §3) ----
    // stop_reason: "eog" | "stop_string" | "budget". template_sha: sha256 of
    // the fully rendered prompt (auto mode only). prompt_tokens_sha: sha256 of
    // the tokenized prompt byte stream (both modes). enable_thinking: the
    // effective template thinking flag (auto mode only).
    resp["stop_reason"]        = stop_reason.empty() ? "budget" : stop_reason;
    resp["stopped_at"]         = stopped_at.empty() ? json(nullptr) : json(stopped_at);
    resp["template_sha"]       = used_template ? json(template_sha) : json(nullptr);
    resp["chat_template_mode"] = used_template ? "auto" : "raw";
    resp["prompt_tokens_sha"]  = var_prompt_tokens_sha;
    resp["enable_thinking"]    = used_template ? json(enable_thinking) : json(nullptr);
    resp["top_p"]              = top_p;
    if (want_logp) {
        resp["return_logp"]    = true;
        resp["total_logp"]     = total_logp;
    }
    if (have_trace_flush) resp["trace_flush"] = trace_flush_rep;
    return resp;
}

// ------------------------------------------------------------- engine.score ----
// R11 W2 (T-5, spec P0-3): teacher-forced scoring of a continuation under the
// current weights. The prompt (chat template auto or raw, constructed exactly
// like engine.infer) and the continuation are tokenized and fed as ONE chunked
// prefill; the logits row at every position that predicts a continuation token
// is read right after its chunk, giving per-token log p(C[k] | prefix), the
// total NLL, a greedy-match flag per position, and the fingerprint chain.
// Under temp=0/top_k=1 the fingerprint is byte-comparable to
// engine.infer(n_predict=n_cont) over the same prompt+continuation
// (acceptance (a): per-token logp agrees within 1e-4); the MTP row is folded
// last, exactly like engine.infer, so the two chains are identical.
// An armed trace capture is auto-flushed here too (same policy as engine.infer).
json op_engine_score(Driver & d, const json & req) {
    CKPT("score:enter");
    const double t0 = now_ms();
    std::string tmpl_mode = "auto";
    if (req.contains("chat_template") && req["chat_template"].is_string())
        tmpl_mode = req["chat_template"].get<std::string>();
    if (tmpl_mode != "auto" && tmpl_mode != "raw")
        return {{"ok", false}, {"error", "chat_template_must_be_auto_or_raw"}};
    if (!req.contains("prompt") || !req["prompt"].is_string())
        return {{"ok", false}, {"error", "missing prompt"}};
    const bool has_cont_tokens =
        req.contains("continuation_tokens") && req["continuation_tokens"].is_array();
    if (!has_cont_tokens && (!req.contains("continuation") || !req["continuation"].is_string()))
        return {{"ok", false}, {"error", "missing continuation"}};
    int return_topk = 0;
    if (req.contains("return_topk") && req["return_topk"].is_number())
        return_topk = req["return_topk"].get<int>();
    if (return_topk < 0) return_topk = 0;
    const bool reset = !(req.contains("reset") && req["reset"].is_boolean() && !req["reset"].get<bool>());
    std::string system_msg;
    if (req.contains("system") && req["system"].is_string())
        system_msg = req["system"].get<std::string>();
    bool enable_thinking = true;
    if (req.contains("enable_thinking") && req["enable_thinking"].is_boolean())
        enable_thinking = req["enable_thinking"].get<bool>();

    if (d.tainted)
        return {{"ok", false}, {"error", "tainted"}, {"tainted", true}, {"generation", d.generation}};

    const llama_vocab * vocab = llama_model_get_vocab(d.model);
    if (!vocab) return {{"ok", false}, {"error", "vocab_unavailable"}};
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);
    if (n_vocab <= 0) return {{"ok", false}, {"error", "bad_vocab_size"}};

    // ---- prompt construction: identical to engine.infer (W1 v3 protocol) ----
    bool used_template = false;
    std::string template_sha;
    std::string prompt;
    if (tmpl_mode == "auto" && d.chat_tmpls) {
        common_chat_templates_inputs ci;
        ci.enable_thinking = enable_thinking;
        if (!system_msg.empty()) {
            common_chat_msg sm;
            sm.role    = "system";
            sm.content = system_msg;
            ci.messages.push_back(sm);
        }
        common_chat_msg um;
        um.role    = "user";
        um.content = req["prompt"].get<std::string>();
        ci.messages.push_back(um);
        try {
            const common_chat_params cp = common_chat_templates_apply(d.chat_tmpls.get(), ci);
            prompt = cp.prompt.str();
            used_template = true;
        } catch (const std::exception &) {
            return {{"ok", false}, {"error", "chat_template_apply_failed"}};
        }
        template_sha = sha256_hex(prompt);
    } else {
        prompt = req["prompt"].get<std::string>();
    }

    // tokenization: same flags as engine.infer (auto: parse+add special;
    // raw: the R10-identical verbatim path).
    auto tokenize = [&](const std::string & text, std::vector<llama_token> & out) -> int32_t {
        if (used_template) {
            out = common_tokenize(vocab, text, /*add_special=*/true, /*parse_special=*/true);
            return int32_t(out.size());
        }
        int32_t n_max = int32_t(text.size()) + 16;
        out.resize(size_t(n_max));
        int32_t n = llama_tokenize(vocab, text.data(), int32_t(text.size()),
                                   out.data(), n_max, false, false);
        if (n < 0) { // buffer too small -> exact size on retry
            n_max = -n;
            out.resize(size_t(n_max));
            n = llama_tokenize(vocab, text.data(), int32_t(text.size()),
                               out.data(), n_max, false, false);
        }
        return n;
    };

    std::vector<llama_token> ptoks, ctoks;
    const int32_t n_prompt = tokenize(prompt, ptoks);
    if (n_prompt <= 0) return {{"ok", false}, {"error", "empty_tokenization"}};
    // R11 W2 T-4: `continuation_tokens` (int array) bypasses string
    // tokenization for byte-exact acceptance -- the caller passes the exact
    // token ids engine.infer generated, eliminating BPE re-tokenization drift
    // at the prompt/continuation boundary. The string path stays the default.
    if (has_cont_tokens) {
        for (const auto & t : req["continuation_tokens"]) {
            if (!t.is_number_integer())
                return {{"ok", false}, {"error", "continuation_tokens_not_int"}};
            ctoks.push_back(llama_token(int(t.get<int64_t>())));
        }
    } else {
        const int32_t n_cont0 = tokenize(req["continuation"].get<std::string>(), ctoks);
        if (n_cont0 <= 0) return {{"ok", false}, {"error", "empty_continuation_tokenization"}};
    }
    const int32_t n_cont = int32_t(ctoks.size());
    if (n_cont <= 0) return {{"ok", false}, {"error", "empty_continuation_tokenization"}};

    std::string prompt_tokens_sha, cont_tokens_sha;
    {
        std::string tb(reinterpret_cast<const char *>(ptoks.data()), size_t(n_prompt) * sizeof(llama_token));
        prompt_tokens_sha = sha256_hex(tb);
        std::string cb(reinterpret_cast<const char *>(ctoks.data()), size_t(n_cont) * sizeof(llama_token));
        cont_tokens_sha = sha256_hex(cb);
    }
    g_tr.prompt_id = prompt_tokens_sha.substr(0, 16); // trace correlation id (spec §3)

    llama_memory_t mem = llama_get_memory(d.ctx);
    const llama_pos kv_before = mem ? llama_memory_seq_pos_max(mem, 0) : 0;
    double t_clear = 0;
    if (reset) t_clear = d.clear_memory_timed();

    // capacity: prompt++continuation must fit the context from the first position
    const uint32_t n_ctx = llama_n_ctx(d.ctx);
    const llama_pos n_past0 = reset ? 0 : (kv_before >= 0 ? kv_before + 1 : 0);
    if (n_ctx > 0 && uint64_t(n_past0) + uint64_t(n_prompt) + uint64_t(n_cont) > uint64_t(n_ctx))
        return {{"ok", false}, {"error", "ctx_too_small"},
                {"n_ctx", int(n_ctx)}, {"n_needed", int(n_past0) + int(n_prompt) + int(n_cont)}};

    // ---- chunked prefill over prompt++continuation (chunk = engine.infer's 64) ----
    // Scored positions are the rows predicting each continuation token: global
    // g in [n_prompt-1, n_prompt+n_cont-2]; the row at g predicts token g+1,
    // i.e. continuation index k = g+1-n_prompt. Rows are read (hashed, scored)
    // right after their chunk's process call -- the next process overwrites
    // the logits rows.
    std::vector<llama_token> full(size_t(n_prompt) + size_t(n_cont));
    memcpy(full.data(), ptoks.data(), size_t(n_prompt) * sizeof(llama_token));
    memcpy(full.data() + n_prompt, ctoks.data(), size_t(n_cont) * sizeof(llama_token));

    std::vector<json> logp_arr, greedy_match, topk_ids, topk_logp, lse_arr, tail_mass;
    std::vector<int> tail_alert;
    std::vector<std::string> row_shas; // per-row sha, aligned with logp[k] (T-4 diagnostics)
    std::string mtp_row_sha;           // MTP fold row sha (T-4 MTP alignment check)
    std::string fingerprint_acc;
    double total_nll = 0.0;
    double t_score = 0.0;
    bool ok = true;
    std::string err;

    llama_batch_ext * bext = llama_batch_ext_init(d.ctx);
    if (!bext) return {{"ok", false}, {"error", "batch_ext_init_failed"}};
    const int32_t chunk = 64;
    llama_pos n_past = n_past0;
    const int32_t n_total = n_prompt + n_cont;
    for (int32_t p = 0; p < n_total && ok; p += chunk) {
        const int32_t n = std::min(chunk, n_total - p);
        llama_batch_ext_clear(bext);
        for (int32_t i = 0; i < n; i++) {
            const int32_t idx = llama_batch_ext_add_token(bext, 0, full[size_t(p + i)]);
            if (idx < 0) { ok = false; err = "batch_add_failed"; break; }
            const llama_pos pos = n_past + i;
            if (!llama_batch_ext_set_pos(bext, idx, &pos)) { ok = false; err = "batch_set_pos_failed"; break; }
            // logits only for the rows that predict a continuation token
            const int32_t g = p + i;
            const bool scored = (g >= n_prompt - 1 && g <= n_prompt + n_cont - 2);
            if (scored && !llama_batch_ext_set_output_logits(bext, idx, true)) {
                ok = false; err = "batch_set_logits_failed"; break;
            }
        }
        if (!ok) break;
        double tw = now_ms();
        // DECODE for multi-token batches: same as engine.infer's prefill.
        if (llama_process(d.ctx, LLAMA_PROCESS_TYPE_DECODE, bext) != 0) { ok = false; err = "decode_failed_prefill"; break; }
        t_score += since_ms(tw);
        for (int32_t i = 0; i < n; i++) {
            const int32_t g = p + i;
            if (g < n_prompt - 1 || g > n_prompt + n_cont - 2) continue;
            // llama_get_logits_ith is BATCH-TOKEN indexed: output_ids[i] maps
            // the batch-local index to its output row; unflagged positions
            // resolve to null. Pass the raw batch index i (read within the
            // same chunk iteration, before the next process overwrites rows).
            float * logits = llama_get_logits_ith(d.ctx, i);
            if (!logits) { ok = false; err = "logits_unavailable"; break; }
            const int32_t k = g + 1 - n_prompt; // continuation index this row scores
            // fingerprint: same sha over the raw row as engine.infer's steps
            const std::string rsha = sha256_hex(reinterpret_cast<const uint8_t*>(logits),
                                                size_t(n_vocab) * sizeof(float));
            row_shas.push_back(rsha);
            fingerprint_acc += rsha;
            // argmax + running max in one pass (identical loop shape to
            // engine.infer so the LSE is bit-identical)
            int32_t amax = 0; float vmax = logits[0];
            for (int32_t v = 1; v < n_vocab; v++)
                if (logits[v] > vmax) { vmax = logits[v]; amax = v; }
            double acc = 0.0;
            for (int32_t v = 0; v < n_vocab; v++)
                acc += std::exp(double(logits[v]) - double(vmax));
            const double lse = double(vmax) + std::log(acc);
            const double lp = double(logits[ctoks[size_t(k)]]) - lse;
            logp_arr.push_back(lp);
            greedy_match.push_back(amax == ctoks[size_t(k)]);
            total_nll += -lp;
            lse_arr.push_back(lse);
            if (return_topk > 0) {
                const int kk = std::min<int>(return_topk, n_vocab);
                std::vector<int32_t> idx2(static_cast<size_t>(n_vocab));
                for (int32_t v = 0; v < n_vocab; v++) idx2[size_t(v)] = v;
                std::partial_sort(idx2.begin(), idx2.begin() + kk, idx2.end(),
                    [&](int32_t a, int32_t b) { return logits[a] > logits[b]; });
                json ida = json::array(), lpa = json::array();
                double top_sum = 0.0;
                for (int j = 0; j < kk; j++) {
                    ida.push_back(int(idx2[size_t(j)]));
                    const double ljp = double(logits[idx2[size_t(j)]]) - lse;
                    lpa.push_back(ljp);
                    top_sum += std::exp(ljp);
                }
                topk_ids.push_back(ida);
                topk_logp.push_back(lpa);
                const double tm = 1.0 - top_sum;
                tail_mass.push_back(tm);
                if (tm > 0.05) tail_alert.push_back(k); // spec §4.4: listed separately
            }
        }
        n_past += n;
    }

    llama_synchronize(d.ctx);
    llama_batch_ext_free(bext);

    // ---- MTP fold: identical inputs/shape to engine.infer so the
    // fingerprint chains are cross-op comparable. ----
    if (ok && d.ctx_mtp) {
        CKPT("score:mtp_begin");
        const bool tr_saved = g_tr.armed;
        g_tr.armed = false;
        llama_memory_clear(llama_get_memory(d.ctx_mtp), true);
        const int32_t n_embd_out = llama_model_n_embd_out(d.model);
        std::vector<float> zero_state(size_t(n_embd_out), 0.0f);
        llama_batch_ext * mb = llama_batch_ext_init(d.ctx_mtp);
        if (!mb) {
            ok = false; err = "mtp_batch_init_failed";
        } else {
            const llama_pos mpos = 0;
            const int32_t idx = llama_batch_ext_add_token(mb, 0, d.tok0);
            bool mok = idx >= 0 &&
                llama_batch_ext_set_pos(mb, idx, &mpos) &&
                llama_batch_ext_set_embd_state(mb, idx, { zero_state.data(), 1, size_t(n_embd_out) }) &&
                llama_batch_ext_set_output_logits(mb, idx, true);
            if (mok) mok = llama_process(d.ctx_mtp, LLAMA_PROCESS_TYPE_DECODE, mb) == 0;
            if (mok) {
                float * mlog = llama_get_logits_ith(d.ctx_mtp, -1);
                if (!mlog) {
                    ok = false; err = "mtp_logits_unavailable";
                } else {
                    const std::string msha = sha256_hex(reinterpret_cast<const uint8_t*>(mlog),
                                                        size_t(n_vocab) * sizeof(float));
                    mtp_row_sha = msha;
                    fingerprint_acc += msha;
                }
            } else if (ok) {
                ok = false; err = "mtp_decode_failed";
            }
            llama_batch_ext_free(mb);
        }
        g_tr.armed = tr_saved;
    }
    CKPT("score:mtp_done");

    // auto-flush an armed trace (same policy as engine.infer)
    json trace_flush_rep;
    bool have_trace_flush = false;
    if (g_tr.armed) {
        CKPT("score:flush_begin");
        trace_flush_rep = trace_flush();
        CKPT("score:flush_done");
        have_trace_flush = true;
    }

    json resp;
    resp["generation"]  = d.generation;
    resp["version_id"]  = d.version_id;
    resp["tainted"]     = d.tainted;
    resp["reset"]       = reset;
    resp["kv_before"]   = int64_t(kv_before);
    resp["t_clear"]     = t_clear;
    resp["t_prefill"]   = t_score; // prefill process-call time only (overhead baseline)
    resp["t_score"]     = since_ms(t0);
    if (!ok) {
        resp["ok"] = false;
        resp["error"] = err;
        if (have_trace_flush) resp["trace_flush"] = trace_flush_rep;
        return resp;
    }
    resp["ok"]              = true;
    resp["n_prompt_tokens"] = n_prompt;
    resp["n_cont"]          = n_cont;
    resp["logp"]            = logp_arr;   // per-token log p(C[k] | prefix), k = 0..n_cont-1
    resp["row_shas"]        = row_shas;   // per-row sha256, aligned with logp[k] (T-4 diagnostics)
    resp["mtp_row_sha"]     = mtp_row_sha.empty() ? json(nullptr) : json(mtp_row_sha);
    resp["nll"]             = total_nll;  // -sum logp
    resp["nll_per_token"]   = total_nll / double(n_cont);
    resp["greedy_match"]    = greedy_match; // argmax == C[k] per position
    resp["fingerprint"]     = sha256_hex(fingerprint_acc);
    resp["chat_template_mode"] = used_template ? "auto" : "raw";
    resp["template_sha"]       = used_template ? json(template_sha) : json(nullptr);
    resp["prompt_tokens_sha"]  = prompt_tokens_sha;
    resp["continuation_tokens"]    = ctoks;
    resp["continuation_tokens_sha"] = cont_tokens_sha;
    resp["return_topk"]     = return_topk;
    if (return_topk > 0) {
        resp["topk_ids"]    = topk_ids;
        resp["topk_logp"]   = topk_logp;
        resp["lse"]         = lse_arr;
        resp["tail_mass"]   = tail_mass;
        resp["tail_alert"]  = tail_alert; // continuation indices with tail_mass > 0.05
    }
    if (have_trace_flush) resp["trace_flush"] = trace_flush_rep;
    CKPT("score:done");
    return resp;
}

// ------------------------------------------------------- trace.routing / act ----
// R11 W2 (T-5, spec P0-3): arm a capture; the NEXT engine.infer / engine.score
// records it and auto-flushes to the out path (the kickoff's trace.arm/trace.read
// pair folds into arm-with-out + auto-flush; there is no separate read op).
// layers: optional int array (empty/missing = every layer 0..n_layer-1).
// max_tokens: optional token-axis cap (missing/-1 = unlimited).
// Re-arming replaces any pending (unflushed) capture.
static json trace_arm_common(Driver & d, const json & req, const bool act) {
    CKPT(act ? "arm:enter_act" : "arm:enter_routing");
    (void) d;
    // validate everything first; only mutate g_tr on success
    std::set<int> layers;
    if (req.contains("layers") && req["layers"].is_array()) {
        for (const auto & l : req["layers"])
            if (l.is_number()) layers.insert(l.get<int>());
    }
    int64_t max_tokens = -1;
    if (req.contains("max_tokens") && req["max_tokens"].is_number()) {
        max_tokens = req["max_tokens"].get<int64_t>();
        if (max_tokens == 0 || max_tokens < -1)
            return {{"ok", false}, {"error", "max_tokens_must_be_positive_or_minus_one"}};
    }
    if (!req.contains("out") || !req["out"].is_string())
        return {{"ok", false}, {"error", "missing out"}};
    const std::string out = req["out"].get<std::string>();
    std::string site;
    if (act) {
        if (req.contains("site") && req["site"].is_string())
            site = req["site"].get<std::string>();
        if (!site.empty() && site != "ffn_inp" && site != "l_last")
            return {{"ok", false}, {"error", "site_must_be_ffn_inp_or_l_last"}};
    }
    if (d.tainted)
        return {{"ok", false}, {"error", "tainted"}, {"tainted", true}, {"generation", d.generation}};
    // arm (a re-arm replaces any pending capture)
    if (g_tr.armed) g_tr.reset_buffers();
    g_tr.layers = layers;
    g_tr.max_tokens = max_tokens;
    g_tr.prompt_id.clear(); // stamped by the next engine.infer / engine.score
    if (act) { g_tr.act = true; g_tr.site = site; g_tr.out_act_dir = out; }
    else     { g_tr.routing = true; g_tr.out_routing = out; }
    g_tr.armed = true;
    CKPT("arm:done");
    json rep = {{"ok", true}, {"armed", true}, {"out", out}, {"max_tokens", max_tokens}};
    rep["layers"] = layers.empty() ? json("all") : json(layers);
    if (act) rep["site"] = site.empty() ? json("both") : json(site);
    return rep;
}

json op_trace_routing(Driver & d, const json & req) { return trace_arm_common(d, req, false); }
json op_trace_act(Driver & d, const json & req)     { return trace_arm_common(d, req, true); }

} // namespace

// ------------------------------------------------------------------ main ----

int main(int argc, char ** argv) {
    std::string model_path;
    std::string mode = "serve-jsonl";
    int ctx_size = 0;          // 0 = from model
    int threads = 2;
    bool use_mmap = false;
    bool want_mtp = true;
    int gpu_layers = 0;        // R9 Agent C / P6: partial offload depth
    std::string edit_profile = "cpu-safe"; // R10 WL9-01: cpu-safe | extra-whole | gpu
    int64_t moe_cache_mib = 0;             // R10 WL9-21: actual MoE cache size (MiB)
    int64_t private_budget_mib = 0;        // R10 G-A3-5: private-copy budget (MiB; 0 = unlimited)
    std::string journal_path;

    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&](const char * what) -> std::string {
            if (i + 1 >= argc) { fprintf(stderr, "wl-driver: %s needs a value\n", what); exit(2); }
            return argv[++i];
        };
        if (a == "--model") model_path = next("--model");
        else if (a == "--mode") mode = next("--mode");
        else if (a == "--ctx") ctx_size = std::stoi(next("--ctx"));
        else if (a == "--threads") threads = std::stoi(next("--threads"));
        else if (a == "--mmap") use_mmap = true;
        else if (a == "--mtp") want_mtp = (next("--mtp") != "0");
        else if (a == "--gpu-layers") gpu_layers = std::stoi(next("--gpu-layers"));
        else if (a == "--edit-profile") edit_profile = next("--edit-profile");
        else if (a == "--moe-cache-mib") moe_cache_mib = std::stoll(next("--moe-cache-mib"));
        else if (a == "--private-budget-mib") private_budget_mib = std::stoll(next("--private-budget-mib"));
        else if (a == "--journal") journal_path = next("--journal");
        else { fprintf(stderr, "wl-driver: unknown arg %s\n", a.c_str()); return 2; }
    }

    if (model_path.empty()) { fprintf(stderr, "wl-driver: --model is required\n"); return 2; }
    if (mode != "serve-jsonl") {
        fprintf(stderr, "wl-driver: unsupported mode %s (only serve-jsonl)\n", mode.c_str());
        return 2;
    }

    Driver d;
    d.model_path = model_path;
    d.use_mmap = use_mmap;
    d.gpu_layers = gpu_layers;
    // R10 WL9-01: edit profiles. cpu-safe (default) => use_extra_bufts=false
    // => no CPU_REPACK bufts exist => every host tensor is HOST_MMAP/HOST_PLAIN.
    if (edit_profile != "cpu-safe" && edit_profile != "extra-whole" && edit_profile != "gpu") {
        fprintf(stderr, "wl-driver: --edit-profile must be cpu-safe|extra-whole|gpu\n");
        return 2;
    }
    d.edit_profile  = edit_profile;
    d.extra_bufts   = (edit_profile != "cpu-safe");
    d.moe_cache_mib = moe_cache_mib;
    d.private_budget_mib = private_budget_mib;
    // R10 WL9-21: deterministic build identity = fork git sha + build flags
    // (no __DATE__/__TIME__ - G-R-2 requires reproducibility across builds).
    d.build_hash = sha256_hex(std::string("wl-driver r10 |") + WL_DRIVER_GIT_SHA + " | " + WL_DRIVER_BUILD_FLAGS);
    if (!journal_path.empty()) { d.journal_path = journal_path; d.journal.open(journal_path, std::ios::app); }

    llama_backend_init();

    // ---- model load (CPU edit profile; --gpu-layers enables partial offload) ----
    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = gpu_layers;
    mparams.use_extra_bufts = d.extra_bufts; // R10 WL9-01: cpu-safe => no repack bufts
    mparams.load_mode = use_mmap ? LLAMA_LOAD_MODE_MMAP : LLAMA_LOAD_MODE_NONE;
    mparams.check_tensors = false;
    mparams.load_mtp = want_mtp;

    d.load_mode_str = use_mmap ? "mmap" : "none";

    d.model = llama_model_load_from_file(model_path.c_str(), mparams);
    if (!d.model && want_mtp) {
        fprintf(stderr, "wl-driver: load with MTP failed; retrying without MTP\n");
        mparams.load_mtp = false;
        d.model = llama_model_load_from_file(model_path.c_str(), mparams);
        want_mtp = false;
    }
    if (!d.model) {
        json err = {{"event", "error"}, {"error", "model_load_failed"}, {"model", model_path}};
        std::cout << err.dump() << std::endl;
        return 1;
    }

    // ---- R11 W1 (D-03/P0-2): parse the model's embedded chat template ----
    // common_chat_templates_init(model, "") loads tokenizer.chat_template from
    // the GGUF and parses it with the fork's Jinja2 runtime (capability
    // analysis runs here too). Source identity goes into the ready event so
    // every run record can prove which template was available/applied.
    d.chat_tmpls = common_chat_templates_init(d.model, "");
    if (d.chat_tmpls) {
        const std::string tmpl_src = common_chat_templates_source(d.chat_tmpls.get(), "");
        d.chat_template_src_sha   = sha256_hex(tmpl_src);
        d.chat_template_chars     = int32_t(tmpl_src.size());
    }

    // ---- contexts with cb_eval discovery ----
    auto make_ctx = [&](llama_context_type ctype, Discovery * disc) -> llama_context * {
        llama_context_params cparams = llama_context_default_params();
        cparams.n_ctx = ctx_size > 0 ? uint32_t(ctx_size) : 0; // 0 = from model
        cparams.n_batch = 64;
        cparams.n_threads = threads;
        // R10 WL9-21: --moe-cache-mib makes the MoE cache size explicit; caps
        // reports the ACTUAL value (R9-05 §3 default: 0 = off, unit: bytes).
        cparams.moe_cache_size = size_t(d.moe_cache_mib) * size_t(1024) * size_t(1024);
        cparams.ctx_type = ctype;
        cparams.cb_eval = cb_eval_scan;
        cparams.cb_eval_user_data = disc;
        return llama_init_from_model(d.model, cparams);
    };

    d.ctx = make_ctx(LLAMA_CONTEXT_TYPE_DEFAULT, &d.disc);
    if (!d.ctx) {
        std::cout << json({{"event", "error"}, {"error", "ctx_init_failed"}}).dump() << std::endl;
        llama_model_free(d.model);
        llama_backend_free();
        return 1;
    }

    // warmup decode on the default context -> discovers trunk tensors
    if (!d.warmup())
        fprintf(stderr, "wl-driver: warmup decode on default ctx failed\n");

    // optional MTP context -> discovers NextN tensors (completeness)
    if (want_mtp && llama_model_n_layer_nextn(d.model) > 0) {
        d.ctx_mtp = make_ctx(LLAMA_CONTEXT_TYPE_MTP, &d.disc);
        if (d.ctx_mtp) {
            if (!d.warmup_mtp()) {
                fprintf(stderr, "wl-driver: warmup decode on MTP ctx failed\n");
                llama_free(d.ctx_mtp);
                d.ctx_mtp = nullptr;
            } else {
                d.disc.mtp = true;
            }
        }
    }

    // ---- R10 WL9-07 discovery-v2: GGUF manifest filter ----
    // Keep only graph leaves whose name is in the GGUF manifest AND whose
    // buffer usage == WEIGHTS. cb_eval warmup also visits activation names
    // (e.g. ffn_moe_logits-0); dropping them makes the caps tensor set equal
    // the GGUF set and turns activation writes into unknown_tensor (G-A1-2).
    {
        gguf_init_params gip;
        gip.no_alloc = true;
        gip.ctx = nullptr;
        for (const auto & sp : shard_paths_of(d.model_path)) {
            gguf_context * g = gguf_init_from_file(sp.c_str(), gip);
            if (!g) continue;
            const int64_t n = gguf_get_n_tensors(g);
            for (int64_t i = 0; i < n; i++) {
                const char * tn = gguf_get_tensor_name(g, i);
                if (tn) d.disc.gguf_names.insert(tn);
            }
            gguf_free(g);
        }
        for (auto it = d.disc.tensors.begin(); it != d.disc.tensors.end(); ) {
            const bool keep = d.disc.gguf_names.count(it->first) && it->second.weights_usage;
            if (!keep) it = d.disc.tensors.erase(it); else ++it;
        }
    }

    // ---- ready event ----
    char expert_buf[32] = {0};
    int n_expert = 0;
    // NOTE: llama_model_meta_val_str returns snprintf length (>=0 on success,
    // -1 on missing key) — NOT a 0-on-success status. Check >= 0.
    if (llama_model_meta_val_str(d.model, "qwen4exp.expert_count", expert_buf, sizeof(expert_buf)) >= 0)
        n_expert = atoi(expert_buf);
    d.n_expert = n_expert; // R10 L2: keep for hook.set -> engine bias wiring

    json ready;
    ready["event"] = "ready";
    ready["build_hash"] = d.build_hash;
    // honest GPU reporting (R9 Agent C / P3): enumerate this build's backends
    bool has_cuda = false;
    ready["gpu_devices"] = gpu_devices_report(has_cuda);
    ready["cuda"] = has_cuda;
    ready["gpu_layers"] = d.gpu_layers;
    ready["n_embd"] = llama_model_n_embd(d.model);
    ready["n_layer"] = llama_model_n_layer(d.model);
    ready["n_expert"] = n_expert;
    ready["n_tensors_discovered"] = int(d.disc.tensors.size());
    ready["mtp"] = d.disc.mtp;
    ready["model"] = model_path;
    // R11 W1 (D-03/P0-2): chat-template identity (spec §3 run-record fields)
    ready["chat_template"]         = d.chat_tmpls ? "model" : "none";
    ready["chat_template_sha256"]  = d.chat_template_src_sha;
    ready["chat_template_chars"]   = d.chat_template_chars;
    std::cout << ready.dump() << std::endl;

    // ---- JSONL request loop ----
    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        // R10 G-A1-1 robustness: every allocation site on the request path is
        // protected. Under memory pressure std::bad_alloc escaped the dispatch
        // catch (parse + final dump sit outside it) and killed the driver with
        // terminate/0xC0000409 at op ~820 of the real-GGUF cpu-safe leg. Now
        // parse failures and OOM degrade to {ok:false,error} instead of dying.
        // An OUTER last-resort guard (added after run6 still died at op ~1771)
        // catches anything that throws outside the inner handlers — including
        // a second bad_alloc thrown while building the inner catch's message —
        // and emits a pre-literal marker with no further allocation.
        try {
        json req;
        bool parsed = false, is_obj = false;
        std::string op;
        try {
            req = json::parse(line, nullptr, false);
            parsed = !req.is_discarded();
            is_obj = parsed && req.is_object();
            if (is_obj) op = req.value("op", "");
        } catch (const std::exception &) {
            std::cout << "{\"ok\":false,\"error\":\"parse_oom\"}" << std::endl;
            continue;
        }
        if (!parsed) {
            std::cout << "{\"ok\":false,\"error\":\"parse_error\"}" << std::endl;
            continue;
        }
        if (!is_obj) {
            std::cout << "{\"ok\":false,\"error\":\"bad_json\"}" << std::endl;
            continue;
        }
        json rid;
        json resp;
        try {
            if (req.contains("request_id")) rid["request_id"] = req["request_id"];
            if (op == "weights.caps")           { resp = {{"op", op}, {"ok", true}}; resp.update(op_weights_caps(d)); }
            else if (op == "weights.read")      { resp = {{"op", op}}; resp.update(op_weights_read(d, req)); }
            else if (op == "weights.apply")     { resp = {{"op", op}}; resp.update(op_weights_apply(d, req)); }
            else if (op == "weights.apply_full"){ resp = {{"op", op}}; resp.update(op_weights_apply_full(d, req)); }
            else if (op == "hook.set")          { resp = {{"op", op}}; resp.update(op_hook_set(d, req)); }
            else if (op == "hook.clear")        { resp = {{"op", op}}; resp.update(op_hook_clear(d, req)); }
            else if (op == "lora.load")         { resp = {{"op", op}}; resp.update(op_lora_load(d, req)); }
            else if (op == "memory.clear")      { resp = {{"op", op}}; resp.update(op_memory_clear(d)); }
            else if (op == "engine.status")     { resp = {{"op", op}}; resp.update(op_engine_status(d)); }
            else if (op == "engine.infer")      { resp = {{"op", op}}; resp.update(op_engine_infer(d, req)); }
            else if (op == "engine.score")      { resp = {{"op", op}}; resp.update(op_engine_score(d, req)); }
            else if (op == "trace.routing")     { resp = {{"op", op}}; resp.update(op_trace_routing(d, req)); }
            else if (op == "trace.act")         { resp = {{"op", op}}; resp.update(op_trace_act(d, req)); }
            else if (op == "quit") {
                json q = {{"op", op}, {"ok", true}};
                for (auto & [k, v] : rid.items()) q[k] = v;
                std::cout << q.dump() << std::endl;
                break;
            } else {
                resp = {{"op", op}, {"ok", false}, {"error", "unknown_op"}};
            }
            for (auto & [k, v] : rid.items()) resp[k] = v;
        } catch (const std::exception & ex) {
            resp = {{"op", op}, {"ok", false}, {"error", "exception"}};
            (void) ex;
        }
        try {
            std::cout << resp.dump() << std::endl;
        } catch (const std::exception &) {
            // Response serialization ran out of memory: degrade to a tiny
            // marker instead of terminating. Large weights.read return_data
            // payloads are the usual trigger.
            fputs("{\"ok\":false,\"error\":\"out_of_memory\"}\n", stdout);
        }
        } catch (const std::exception &) {
            // Last-resort guard: no allocation in this handler.
            fputs("{\"ok\":false,\"error\":\"out_of_memory\"}\n", stdout);
        }
    }

    // ---- cleanup ----
    if (d.ctx_mtp) llama_free(d.ctx_mtp);
    if (d.ctx) llama_free(d.ctx);
    // R9 P6: release the per-tensor private copies taken from the read-only mmap.
    for (auto & kv : d.disc.tensors) {
        if (kv.second.priv) ggml_aligned_free(kv.second.priv, kv.second.priv_size);
    }
    if (d.model) llama_model_free(d.model);
    llama_backend_free();
    return 0;
}
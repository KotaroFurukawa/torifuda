// CUDA entry points for the Qwen4 mixers. One serial client on device 0.
// The caller owns the device tensors and uses its current CUDA stream.
#include "q4_attn.hpp"
#include "q4_gdn.hpp"
#include "q4_glue.hpp"
#include "strata/kernels/mrope.hpp"
#include "strata/q4lite/q4_ple.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>

static_assert(CUDART_VERSION == 12060, "CUDA 12.6 headers required");
static_assert(__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ == 6 &&
              __CUDACC_VER_BUILD__ == 85, "nvcc 12.6.85 required");
#ifdef __CUDA_ARCH__
static_assert(__CUDA_ARCH__ == 860, "sm_86 required");
#endif

using namespace strata::q4lite;

namespace {
std::string error;
GdnShape gs;
GdnState gdn;
GdnScratch scratch;
AttnShape as;
AttnState attn;
AttnScratch work;
void *recurrent, *attention, *temporary;
int capacity, block_limit;

const char* check(cudaError_t status) {
    return status == cudaSuccess ? nullptr : cudaGetErrorString(status);
}

// A few concurrent SMs can issue more PCIe reads than the copy engine on
// sm_86. This is ordinary DMA from the pinned CPU ring, never an SSD mapping.
__global__ void read_staging(int count, const int4* __restrict__ src, int4* __restrict__ dst) {
    // Keep both the index and the stride signed. With CUDA 13.0 on sm_86
    // this reaches full bandwidth with fewer blocks than an unsigned step.
    const int start = blockIdx.x * blockDim.x + threadIdx.x;
    const int step = gridDim.x * blockDim.x;
    for (int i = start; i < count; i += step) dst[i] = src[i];
}

}  // namespace

extern "C" const char* clef_transfer(int bytes, cudaStream_t stream, void* host, int4* dst, int blocks) {
    if (!stream || !host || !dst || bytes <= 0 || bytes % 16 || blocks < 1 || blocks > 16)
        return "invalid transfer";
    void* mapped = nullptr;
    if (auto err = check(cudaHostGetDevicePointer(&mapped, host, 0))) return err;
    read_staging<<<blocks, 256, 0, stream>>>(bytes / 16, static_cast<const int4*>(mapped), dst);
    return check(cudaGetLastError());
}

// A logical tile can span both caches and the packed pinned ring. Only a
// few SMs issue PCIe reads. The remaining blocks copy resident rows in parallel.
// Negative entries consume one staged row, 0..255 select base slots, >=256
// select supplemental slots. No row is written by both sets of blocks.
__global__ void assemble(int n, int width, const int* sources, const int4* host,
                         const int4* base, const int4* extra, int4* dst, int readers) {
    const bool pci = blockIdx.x < readers;
    const int start = (pci ? blockIdx.x : blockIdx.x - readers) * 256 + threadIdx.x;
    const int step = (pci ? readers : gridDim.x - readers) * 256;
    int packed = 0;
    for (int i = 0; i < n; ++i) {
        const int id = sources[i];
        if (pci != (id < 0)) continue;
        const int4* src = pci ? host + packed++ * width :
                          id < 256 ? base + id * width : extra + (id - 256) * width;
        for (int j = start; j < width; j += step) dst[i * width + j] = src[j];
    }
}

extern "C" const char* clef_assemble(int n, int bytes, cudaStream_t stream, const int* sources,
                                     void* host, const int4* base, const int4* extra, int4* dst, int readers) {
    if (!stream || !sources || !host || !dst || n < 1 || n > 48 ||
        bytes <= 0 || bytes % 16 || readers < 1 || readers > 16)
        return "invalid mixed tile";
    void* mapped = nullptr;
    if (auto err = check(cudaHostGetDevicePointer(&mapped, host, 0))) return err;
    assemble<<<readers + 128, 256, 0, stream>>>(n, bytes / 16, sources,
        static_cast<const int4*>(mapped), base, extra, dst, readers);
    return check(cudaGetLastError());
}

namespace {
// One serial client. Keep diagnostics alive across rollback, including when
// Strata's error string or CUDA's last error changes during cleanup.
char mixer_error[1024];

void record(const char* stage, const char* detail) {
    const size_t used = std::strlen(mixer_error);
    std::snprintf(mixer_error + used, sizeof(mixer_error) - used, "%s%s: %s",
                  used ? " / cleanup " : "", stage, detail);
}

void observe(const char* stage, cudaError_t status) {
    if (auto e = check(status)) record(stage, e);
}

// Called only after taking ownership, even if Strata created just one RoPE table.
const char* release_mixer() {
    capacity = block_limit = 0;
    observe("synchronize", cudaDeviceSynchronize());
    strata::kernels::mrope_table_set(nullptr);
    gdn = {};
    scratch = {};
    attn = {};
    work = {};
    if (temporary) observe("free temporary", cudaFree(temporary));
    if (attention) observe("free attention", cudaFree(attention));
    if (recurrent) observe("free recurrent", cudaFree(recurrent));
    temporary = attention = recurrent = nullptr;
    try {
        attn_global_release();
    } catch (...) {
        record("attn_global_release", "Strata exception");
    }
    observe("CUDA last error", cudaGetLastError());
    return *mixer_error ? mixer_error : nullptr;
}

// Commit an output pointer only on successful allocation.
const char* allocate(void*& target, size_t bytes) {
    void* ptr = nullptr;
    if (auto e = check(cudaMalloc(&ptr, bytes))) return e;
    target = ptr;
    return nullptr;
}
}  // namespace

extern "C" const char* clef_init_v2(int n, int chunk) {
    if (n < 8 || n > 65536 || n % 4 || capacity || chunk < 4 || chunk > std::min(16384, n) || chunk % 4)
        return "invalid mixer capacity";
    mixer_error[0] = 0;
    const char* stage = "attn_global_init";
    auto rollback = [&](const char* detail) {
        record(stage, detail);
        cudaGetLastError();  // consume the reported failure before checking cleanup
        return release_mixer();
    };
    try {
        error.clear();
        if (!attn_global_init(as, n, error)) return rollback(error.c_str());
        // Strata doesn't return the two table copy statuses individually.
        if (auto e = check(cudaGetLastError())) return rollback(e);
        stage = "recurrent";
        const size_t s = gdn_state_bytes(gs);
        if (auto e = allocate(recurrent, s + gdn_hist_bytes(gs))) return rollback(e);
        gdn.S = static_cast<float*>(recurrent);
        gdn.hist = gdn.S + s / sizeof(float);
        stage = "attention";
        if (auto e = allocate(attention, attn_state_bytes(as, n))) return rollback(e);
        stage = "temporary";
        const size_t bytes = std::max(gdn_scratch_bytes(gs, chunk), attn_scratch_bytes(as, chunk, n));
        if (auto e = allocate(temporary, bytes)) return rollback(e);
        stage = "gdn_scratch_assign";
        if (!gdn_scratch_assign(gs, chunk, temporary, scratch)) return rollback("Strata mixer allocation");
        stage = "attn_state_assign";
        if (!attn_state_assign(as, n, attention, attn)) return rollback("Strata mixer allocation");
        stage = "attn_scratch_assign";
        if (!attn_scratch_assign(as, chunk, n, temporary, work)) return rollback("Strata mixer allocation");
        stage = "synchronize";
        if (auto e = check(cudaDeviceSynchronize())) return rollback(e);
    } catch (...) {
        return rollback("Strata exception");
    }
    block_limit = chunk;
    capacity = n;
    return nullptr;
}

extern "C" const char* clef_close() {
    if (!capacity) return nullptr;
    mixer_error[0] = 0;
    return release_mixer();
}

extern "C" const char* clef_gdn(int n, cudaStream_t stream, int offset, const float* conv, const float* a_log,
    const float* bias, const float* norm, const float* qkv, const float* z,
    const float* a, const float* b, float* out) {
    if (n < 1 || n > block_limit || offset < 0 || offset > capacity - n) return "GDN length";
    if (offset == 0) gdn_state_reset(gs, gdn, stream);
    GdnWeights w{conv, a_log, bias, norm};  // a_log here is already -exp(A_log)
    if (!gdn_run(gs, w, gdn, scratch, qkv, z, a, b, n, out, stream, error)) return error.c_str();
    return check(cudaGetLastError());
}

extern "C" const char* clef_attn(int n, cudaStream_t stream, int offset, const int32_t* positions,
    const float* qg, const float* kg, const float* iq, const float* ik,
    const float* q, const float* k, const float* v, const float* index, float* out) {
    if (n < 1 || n > block_limit || offset < 0 || offset > capacity - n) return "QSA length";
    strata::kernels::mrope_table_set(positions);
    if (offset == 0) attn_state_reset(as, attn, stream);
    AttnWeights w{qg, kg, iq, ik};
    const bool ok = attn_run(as, w, attn, work, q, k, v, index, n, offset, out, stream, error);
    strata::kernels::mrope_table_set(nullptr);
    if (!ok) return error.c_str();
    return check(cudaGetLastError());
}

extern "C" const char* clef_rows(int n, const int32_t* ids, const int64_t* mult,
    const int64_t* vocab, const int64_t* offset, uint32_t* rows) {
    PleHash hash;
    hash.mult.assign(mult, mult + 3);
    hash.vocab.assign(vocab, vocab + 16);
    hash.offset.assign(offset, offset + 16);
    int32_t ctx[2] = {hash.eos, hash.eos};
    hash.rows(ids, n, ctx, rows);
    return nullptr;
}

extern "C" const char* clef_ple(int n, cudaStream_t stream, float* h, float* key,
    const float* value, const float* nk, const float* nq, const float* nc, const float* conv,
    float* tmp, float* hist) {
    gpu::hc_norm(key, nk, n, 4, 2048, 1e-6f, tmp, stream);
    gpu::hc_norm(h, nq, n, 4, 2048, 1e-6f, tmp + n * 8192, stream);
    gpu::ple_gate(tmp, tmp + n * 8192, value, n, 4, 2048, key, stream);
    gpu::hc_norm(key, nc, n, 4, 2048, 1e-6f, tmp, stream);
    gpu::ple_conv_add(h, key, tmp, conv, hist, hist + 8192 * 9, n, 8192, 4, 3, stream);
    return check(cudaGetLastError());
}

extern "C" const char* clef_norm(int n, cudaStream_t s, const float* h, const float* w, float* out) {
    gpu::hc_norm(h, w, n, 4, 2048, 1e-6f, out, s);
    return check(cudaGetLastError());
}

extern "C" const char* clef_mix(int n, cudaStream_t s, const float* u, const float* hn, float* x) {
    gpu::hc_mix(u, hn, n, 4, 2048, x, s);
    return check(cudaGetLastError());
}

// Adapted from Strata q4_glue.cu hc_mix_kernel, pinned at 7db5058.
// The projection already rounds to BF16. Promote only in the consumer.
namespace {
__global__ void mix_bf16(const __nv_bfloat16* u, const float* hn, float* x) {
    const int t = blockIdx.y, d = blockIdx.x * blockDim.x + threadIdx.x;
    float sum = 0.0f;
    for (int c = 0; c < 4; ++c) {
        const size_t i = (static_cast<size_t>(t) * 4 + c) * 2048 + d;
        sum += (1.0f / (1.0f + expf(-__bfloat162float(u[i])))) * hn[i];
    }
    x[static_cast<size_t>(t) * 2048 + d] = sum / 4.0f;
}
}
extern "C" const char* clef_mix_bf16(int n, cudaStream_t s, const __nv_bfloat16* u,
                                     const float* hn, float* x) {
    mix_bf16<<<dim3(8, n), 256, 0, s>>>(u, hn, x);
    return check(cudaGetLastError());
}

extern "C" const char* clef_inject(int n, cudaStream_t s, float* h, const float* y, const float* raw) {
    gpu::hc_inject(h, y, raw, n, 4, 2048, s);
    return check(cudaGetLastError());
}

extern "C" const char* clef_route(int n, cudaStream_t s, const float* logits, int* idx, float* weights) {
    gpu::route_topk(logits, n, 256, 8, true, idx, weights, s);
    return check(cudaGetLastError());
}

extern "C" const char* clef_merge(int n, cudaStream_t s, const float* ye, const float* weights,
    const float* sh, const float* sg, const float* raw, float* h) {
    gpu::moe_merge_inject_n(ye, weights, sh, sg, raw, n, 8, 2048, 4, h, s);
    return check(cudaGetLastError());
}

namespace {
// One index array is shared by the forward gather and inverse scatter.
// A padded row never contributes to the final sum.
__global__ void gather_tokens(const int32_t* pos, const int4* x, int4* output) {
    int token = max(pos[blockIdx.x], 0) / 8;
    output[blockIdx.x * 256 + threadIdx.x] = x[token * 256 + threadIdx.x];
}

__global__ void scatter_tokens(const int32_t* pos, const __nv_bfloat16* y, float* out) {
    int row = pos[blockIdx.x];
    if (row < 0) return;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int column = threadIdx.x + i * 256;
        out[row * 2048 + column] = __bfloat162float(y[blockIdx.x * 2048 + column]);
    }
}
}

extern "C" const char* clef_take(int n, cudaStream_t s, const int32_t* pos, const int4* x, int4* out) {
    gather_tokens<<<n, 256, 0, s>>>(pos, x, out);
    return check(cudaGetLastError());
}

extern "C" const char* clef_scatter(int n, cudaStream_t s, const int32_t* pos,
    const __nv_bfloat16* y, float* out) {
    scatter_tokens<<<n, 256, 0, s>>>(pos, y, out);
    return check(cudaGetLastError());
}

#include <cuda_bf16.h>
#include <cstdint>

using BF = __nv_bfloat16;
constexpr int stride = 3 * 1024 * 1024 * sizeof(BF);

// Short, lightly routed experts may run on either processor. One warp mirrors
// the two AVX-512 vectors in cpu.cpp. Preserve the FMA order, horizontal
// sum tree, BF16 weight rounding and projection boundaries on both devices.
namespace {
template<bool down, int rows>
__global__ void small(const uint8_t* base, const int* index, const int* pos,
                      const BF* x, void* y) {
    constexpr int K = down ? 512 : 2048, N = down ? 2048 : 1024;
    const int e = blockIdx.y, lane = threadIdx.x % 32;
    const int col = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const auto* raw = base + (index ? index[e] : e) * stride;
    const int offset = (down ? 1024 * 2048 : 0) + col * K;
    const BF* input[rows];
    float acc[rows] = {};
    #pragma unroll
    for (int r = 0; r < rows; ++r)
        input[r] = x + (down ? e * rows + r : max(pos[e * 8 + r], 0) / 8) * K;
    #pragma unroll 4
    for (int j = 0; j < K; j += 32) {
        int i = offset + j + lane;
        float weight = __bfloat162float(reinterpret_cast<const BF*>(raw)[i]);
        #pragma unroll
        for (int r = 0; r < rows; ++r)
            acc[r] = __fmaf_rn(weight, __bfloat162float(input[r][j + lane]), acc[r]);
    }
    #pragma unroll
    for (int r = 0; r < rows; ++r) {
        float a = acc[r];
        #pragma unroll
        for (int d = 16; d; d >>= 1)
            a = __fadd_rn(a, __shfl_down_sync(0xffffffffu, a, d));
        if (lane != 0) continue;
        BF b = __float2bfloat16_rn(a);
        if constexpr (down) {
            int p = pos[e * 8 + r];
            if (p >= 0) static_cast<float*>(y)[p * N + col] = __bfloat162float(b);
        } else static_cast<BF*>(y)[(e * rows + r) * N + col] = b;
    }
}

template<bool down>
void short_project(int n, int rows, cudaStream_t stream, const uint8_t* data, const int* index,
                   const int* pos, const BF* x, void* y) {
    dim3 grid((down ? 2048 : 1024) / 4, n);
    auto launch = [&](auto kernel) {
        kernel<<<grid, 128, 0, stream>>>(data, index, pos, x, y);
    };
    if (rows == 1) launch(small<down, 1>);
    else if (rows == 2) launch(small<down, 2>);
    else launch(small<down, 4>);
}
}

extern "C" const char* clef_small(int n, int rows, cudaStream_t stream, const uint8_t* data,
                                  const int* index, const int* pos, const BF* x, void* y,
                                  int down) {
    if (n < 1 || n > 8 || (rows != 1 && rows != 2 && rows != 4) || !stream || !data ||
        !pos || !x || !y)
        return "invalid short projection";
    auto run = [&](auto up, auto dn) {
        (down ? dn : up)(n, rows, stream, data, index, pos, x, y);
    };
    run(short_project<false>, short_project<true>);
    const auto err = cudaGetLastError();
    return err == cudaSuccess ? nullptr : cudaGetErrorString(err);
}

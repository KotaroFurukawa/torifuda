// Signed int4, consecutive low/high nibbles, one FP16 scale per 32 weights.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

namespace {
constexpr int pairs = (3 * 512 * 2048) / 2;
constexpr int stride = pairs + pairs / 16 * sizeof(__half);
static_assert(stride == 27 * 65536);

__global__ void unpack(const unsigned char* packed, const int* indices, __nv_bfloat162* out) {
    const int row = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const auto* data = packed + (indices ? indices[row] : row) * stride;
    const float scale = __half2float(reinterpret_cast<const __half*>(data + pairs)[i / 16]);
    const int byte = data[i];
    out[row * pairs + i] = __floats2bfloat162_rn(((byte & 15) - 8) * scale, ((byte >> 4) - 8) * scale);
}
}

extern "C" const char* clef_unpack4(int n, cudaStream_t stream, const unsigned char* packed,
                                    const int* indices, __nv_bfloat162* out) {
    if (n < 1 || n > 8 || !stream || !packed || !out) return "invalid Q4 tile";
    unpack<<<dim3(pairs / 256, n), 256, 0, stream>>>(packed, indices, out);
    auto status = cudaGetLastError();
    return status == cudaSuccess ? nullptr : cudaGetErrorString(status);
}

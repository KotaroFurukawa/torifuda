// Match the CUDA short projection's reduction order. Inputs and outputs store rounded BF16.
#include "variant.hpp"
#include <bit>
#include <cstdint>
#include <immintrin.h>
#include <omp.h>

namespace {
using B = uint16_t;
inline float bf(B x) { return std::bit_cast<float>(uint32_t(x) << 16); }
inline B rn(float x) {
    const auto u = std::bit_cast<uint32_t>(x);
    return B((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}
#if defined(TORIFUDA_USE_AVX512)
inline __m512 expand(const B* p) {
    auto x = _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)));
    return _mm512_castsi512_ps(_mm512_slli_epi32(x, 16));
}

template<int K, int rows>
void dot(const B* weights, const B* x, int output, int width, B* y) {
    const B* q = weights + output * K;

    __m512 even[rows] = {}, odd[rows] = {};
    for (int j = 0; j < K; j += 32) {
        auto a = expand(q + j);
        auto b = expand(q + j + 16);
        for (int r = 0; r < rows; ++r) {
            even[r] = _mm512_fmadd_ps(a, expand(x + r * K + j), even[r]);
            odd[r] = _mm512_fmadd_ps(b, expand(x + r * K + j + 16), odd[r]);
        }
    }
    for (int r = 0; r < rows; ++r)
        y[r * width] = rn(_mm512_reduce_add_ps(_mm512_add_ps(even[r], odd[r])));
}

#else
inline __m256 expand(const B* p) {
    auto v = _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p)));
    return _mm256_castsi256_ps(_mm256_slli_epi32(v, 16));
}

template<int K, int rows>
void dot(const B* weights, const B* x, int output, int width, B* y) {
    const B* q = weights + output * K;
    __m256 acc[rows][4] = {};
    for (int j = 0; j < K; j += 32) {
        for (int t = 0; t < 4; ++t) {
            const int offset = j + 8 * t;
            const auto a = expand(q + offset);
            for (int r = 0; r < rows; ++r)
                acc[r][t] = _mm256_fmadd_ps(a, expand(x + r * K + offset), acc[r][t]);
        }
    }
    // Match the warp shuffles at distances 16, 8, 4, 2 and 1 exactly.
    for (int r = 0; r < rows; ++r) {
        const auto a = _mm256_add_ps(acc[r][0], acc[r][2]);
        const auto b = _mm256_add_ps(acc[r][1], acc[r][3]);
        const auto v = _mm256_add_ps(a, b);
        const auto s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
        const auto h = _mm_add_ps(s, _mm_movehl_ps(s, s));
        y[r * width] = rn(_mm_cvtss_f32(_mm_add_ss(h, _mm_shuffle_ps(h, h, 0x55))));
    }
}
#endif

template<int rows>
void compute(int threads, int n, const B* raw, const B* input, B* gate, B* hidden, B* result,
             const int* ids, const B* down, const B* silu) {
    #pragma omp parallel num_threads(threads)
    {
        #pragma omp for schedule(static)
        for (int j = 0; j < n * 1024; ++j) {
            const int e = j / 1024;
            const int id = ids ? ids[e] : e;
            auto a = raw + id * 1024 * 2048;
            dot<2048, rows>(a, input + e * rows * 2048, j % 1024, 1024,
                            gate + e * rows * 1024 + j % 1024);
        }
        #pragma omp for schedule(static)
        for (int j = 0; j < n * rows * 512; ++j) {
            const int i = (j / 512) * 1024 + j % 512;
            // Use the same BF16 SiLU function as the device for every input bit pattern.
            hidden[j] = rn(bf(silu[gate[i]]) * bf(gate[i + 512]));
        }
        #pragma omp for schedule(static)
        for (int j = 0; j < n * 2048; ++j) {
            const int e = j / 2048;
            const int id = ids ? ids[e] : e;
            auto b = down + id * 2048 * 512;
            const int index = j % 2048;
            dot<512, rows>(b, hidden + e * rows * 512, index, 2048,
                           result + e * rows * 2048 + j % 2048);
        }
    }
}
}

extern "C" int TORIFUDA_CPU(cpu_matched)(int rows, int threads, int n, const B* raw, const B* x,
                         B* gate, B* hidden, B* result, const int* ids, const B* down, const B* silu) {
    if (!silu || n < 1 || n > 256 || threads < 1 || threads > 8 || !raw || !down) return -1;
    for (int i = 0; ids && i < n; ++i) if (unsigned(ids[i]) >= 256) return -1;
    auto run = [&]<int rows_>() {
        compute<rows_>(threads, n, raw, x, gate, hidden, result, ids, down, silu);
        return 0;
    };
    switch (rows) {
        case 1: return run.template operator()<1>();
        case 2: return run.template operator()<2>();
        case 4: return run.template operator()<4>();
        default: return -1;
    }
}

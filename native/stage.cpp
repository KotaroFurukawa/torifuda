#include "variant.hpp"
#include <cstdint>
#include <immintrin.h>

namespace {
// Non-temporal stores keep the pinned staging ring out of the last-level cache.
void copy_row(char* dest, const char* src, int bytes) {
#if defined(TORIFUDA_USE_AVX512)
    for (int i = 0; i < bytes; i += 64)
        _mm512_stream_si512(reinterpret_cast<__m512i*>(dest + i), _mm512_loadu_si512(src + i));
#else
    for (int i = 0; i < bytes; i += 32)
        _mm256_stream_si256(reinterpret_cast<__m256i*>(dest + i),
                            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i)));
#endif
}
}

// Stage both contiguous BF16 matrices, gate/up first and then down.
extern "C" void TORIFUDA_CPU(clef_stage)(int n, const int32_t* ids, const char* a, const char* b,
                            char* dst, int threads) {
    const int size = 6 * 1024 * 1024;
    const int unit = 65536;
    const int tiles = size / unit;
    #pragma omp parallel num_threads(threads)
    {
        #pragma omp for schedule(static)
        for (int i = 0; i < n * tiles; ++i) {
            const int row = i / tiles, off = (i % tiles) * unit;
            const int e = ids[row];
            // Remove gate/up in integer space. Even an intermediate pointer
            // past the end of the separate down matrix would be invalid.
            const char* p = off < (4 << 20) ? a + (e << 22) + off :
                                 b + ((e << 21) + (off - (4 << 20)));
            copy_row(dst + i * unit, p, unit);
        }
        _mm_sfence();
    }
}

// Q4 rows contain 1,572,864 packed bytes followed by 98,304 half scales.
extern "C" void TORIFUDA_CPU(clef_stage4)(int n, const int32_t* ids, const char* a, const char*,
                            char* dst, int threads) {
    constexpr int unit = 65536, tiles = 27;
    #pragma omp parallel num_threads(threads)
    {
        #pragma omp for schedule(static)
        for (int i = 0; i < n * tiles; ++i) {
            const int offset = ids[i / tiles] * tiles + i % tiles;
            copy_row(dst + i * unit, a + offset * unit, unit);
        }
        _mm_sfence();
    }
}

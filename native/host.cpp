// Only CPU work. The CLI provides contiguous buffers in the checked BF16 layout.
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <immintrin.h>

namespace {
// Non-temporal stores keep the pinned staging ring out of the 4108's small LLC.
void copy_row(char* dest, const char* src, int bytes) {
    for (int i = 0; i < bytes; i += 64)
        _mm512_stream_si512(reinterpret_cast<__m512i*>(dest + i), _mm512_loadu_si512(src + i));
}
}

// Stage both contiguous BF16 matrices, gate/up first and then down.
extern "C" void clef_stage(int n, const int32_t* ids, const char* a, const char* b,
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
            const char* p = off < (4 << 20) ? a + (e << 22) + off :
                                 b + (e << 21) + off - (4 << 20);
            copy_row(dst + i * unit, p, unit);
        }
        _mm_sfence();
    }
}

// Q4 rows contain 1,572,864 packed bytes followed by 98,304 half scales.
extern "C" void clef_stage4(int n, const int32_t* ids, const char* a, const char*,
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

// The BF16 n-gram table contains 128 shards of 1,250,028 rows. Fetch just the
// 16 rows of each token, reusing the page cache across requests.
extern "C" void clef_gather(int n, const uint32_t* rows, const char* const* base, char* dest) {
    #pragma omp parallel for num_threads(8) schedule(dynamic, 16)
    for (int i = 0; i < n * 16; ++i) {
        const unsigned row = rows[i];
        std::memcpy(dest + i * 256, base[row / 1250028] + (row % 1250028) * 256, 256);
    }
}

// Produce exactly the baseline's stable order in linear time plus a sort
// of at most 256 ids. Metadata is a single contiguous pinned H2D buffer.
extern "C" int clef_plan(int n, int tile, const int* routes, const int* cached,
                         int* ordered, int* plan, int* metadata) {
    if (n < 1 || n > 8 * 16384 || tile < 1 || tile > 48) return -1;
    int counts[256] = {}, offsets[256], active = 0;
    for (int i = 0; i < n; ++i) {
        const unsigned id = routes[i];
        if (id >= 256) return -1;
        if (++counts[id] == 1) ordered[active++] = id;
    }
    std::sort(ordered, ordered + active, [&](int a, int b) {
        // Cache residency must never select a different reduction shape.
        if (counts[a] != counts[b]) return counts[a] > counts[b];
        return a < b;
    });
    int first = 0, groups = 0, used = 0;
    while (first < active) {
        const int end = std::min(active, first + tile);
        bool hit = true;
        for (int i = first; i < end; ++i) hit &= cached[ordered[i]] >= 0;
        const int width = (counts[ordered[first]] + 7) & ~7;
        int* info = plan + groups++ * 4;
        info[0] = first;
        info[1] = end - first;
        info[2] = width;
        info[3] = hit;
        for (int i = first; i < end; ++i) {
            offsets[ordered[i]] = used;
            used += width;
        }
        first = end;
    }
    // Each padded group costs at most tile * sum(counts) + 7 * rows.
    std::fill_n(metadata, used, -1);
    for (int i = 0; i < n; ++i) metadata[offsets[routes[i]]++] = i;
    for (int i = 0; i < active; ++i) metadata[used++] = cached[ordered[i]];
    return groups;
}

// Opt-in Linux GPU test. Link this executable to the shared build, e.g.
// CUDA_INCLUDE=$(uv run --frozen --offline python -c 'import json; print(json.load(open("build/native.json"))["cuda"]["include"])')
// c++ -std=c++17 -I"$CUDA_INCLUDE" tests/native_lifecycle.cpp \
//     "$BUILD/libtorifuda.so" "$CUDART" -ldl \
//     -Wl,-E,-rpath,"$BUILD:$(dirname "$CUDART")" -o "$BUILD/lifecycle"
// Only this executable interposes CUDA calls. No real OOM or failed GPU work.
#include <cuda_runtime_api.h>
#include <dlfcn.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>

extern "C" const char* clef_init_v2(int, int);
extern "C" const char* clef_close();

namespace {
int fail_at, allocations, copies, syncs;
bool fail_free;
std::set<void*> live;

void require(bool ok, const char* why) {
    if (!ok) {
        std::fprintf(stderr, "%s (step=%d, allocations=%d, live=%zu)\n",
                     why, fail_at, allocations, live.size());
        std::exit(1);
    }
}

template<class T> T next(const char* name) {
    auto fn = reinterpret_cast<T>(dlsym(RTLD_NEXT, name));
    require(fn != nullptr, name);
    return fn;
}
}  // namespace

extern "C" cudaError_t cudaMalloc(void** p, size_t size) {
    if (++allocations == fail_at) return cudaErrorMemoryAllocation;
    auto status = next<cudaError_t (*)(void**, size_t)>("cudaMalloc")(p, size);
    require(status == cudaSuccess && live.insert(*p).second, "unexpected allocation");
    return status;
}

extern "C" cudaError_t cudaFree(void* p) {
    if (p) require(live.erase(p) == 1, "free of unowned pointer");
    auto status = next<decltype(&cudaFree)>("cudaFree")(p);
    require(status == cudaSuccess, "real free failed");
    if (p && fail_free) {
        fail_free = false;
        return cudaErrorInvalidValue;
    }
    return status;
}

extern "C" cudaError_t cudaMemcpy(void* dst, const void* src, size_t size, cudaMemcpyKind kind) {
    if (++copies == 3 && fail_at == 6) return cudaErrorInvalidValue;  // page table
    return next<decltype(&cudaMemcpy)>("cudaMemcpy")(dst, src, size, kind);
}

extern "C" cudaError_t cudaDeviceSynchronize() {
    auto status = next<decltype(&cudaDeviceSynchronize)>("cudaDeviceSynchronize")();
    require(status == cudaSuccess, "real synchronization failed");
    return ++syncs == 1 && fail_at == 7 ? cudaErrorUnknown : status;
}

int main(int argc, char** argv) {
    // The pinned build allocates two RoPE tables, then three mixer buffers.
    // Optional single step for isolating failures on older builds.
    const char* stages[] = {"", "attn_global_init", "attn_global_init", "recurrent",
                            "attention", "temporary", "attn_state_assign", "synchronize"};
    const int only = argc > 1 ? std::atoi(argv[1]) : 0;
    require(!only || (only >= 1 && only <= 7), "expected step 1..7");
    require(clef_init_v2(0, 0) && !allocations, "invalid arguments acquired resources");
    for (int step = 1; step <= 7; ++step) {
        if (only && step != only) continue;
        for (int repeat = 0; repeat < 2; ++repeat) {
            fail_at = step;
            allocations = copies = syncs = 0;
            fail_free = repeat && step >= 4;
            auto error = clef_init_v2(4096, 4096);
            require(error && *error, "missing initialization failure");
            require(allocations == (step < 5 ? step : 5), "failure at wrong allocation");
            require(live.empty(), "leaked after failed initialization");
            require(!fail_free, "did not attempt cleanup");
            require(std::strstr(error, stages[step]), "lost primary failure stage");
            if (repeat && step >= 4)
                require(std::strstr(error, "cleanup free"), "lost secondary cleanup error");
            fail_at = 0;
            allocations = copies = syncs = 0;
            require(!clef_init_v2(4096, 4096), "cannot retry without close");
            require(live.size() == 5 && copies == 3 && syncs == 1, "incomplete successful init");
            const auto owned = live;
            require(clef_init_v2(4096, 4096) && clef_init_v2(4096, 3) &&
                    live == owned && allocations == 5 && syncs == 1, "disturbed active mixer");
            require(!clef_close() && live.empty() && !clef_close(), "failed close or repeated close");
        }
        std::printf("step %d: rollback, retry, duplicate protection and close OK\n", step);
    }
    if (only) return 0;
    allocations = 0;
    require(clef_init_v2(4, 4) && clef_init_v2(4096, 8192) && !allocations, "invalid sizes");
    size_t before, after, total;
    require(cudaMemGetInfo(&before, &total) == cudaSuccess, "free memory before retry");
    require(!clef_init_v2(4096, 4096), "final init");
    fail_free = true;
    require(clef_close() && !fail_free && live.empty(), "ignored free error or skipped later frees");
    require(!clef_init_v2(4096, 4096), "retry after free error");
    fail_at = 7;
    syncs = 0;
    fail_free = true;
    auto error = clef_close();
    require(error && std::strstr(error, "synchronize") && std::strstr(error, "cleanup free") &&
            !fail_free && live.empty(), "close lost an error or skipped a free");
    fail_at = 0;
    require(!clef_init_v2(4096, 4096) && !clef_close() && live.empty(), "final retry");
    require(cudaMemGetInfo(&after, &total) == cudaSuccess, "free memory after retry");
    std::printf("close errors and retry OK, live=%zu, free bytes before=%zu after=%zu\n",
                live.size(), before, after);
}

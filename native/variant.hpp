// Compile stage.cpp and cpu.cpp once per target. Only the selected symbols are called.
#pragma once
#if defined(TORIFUDA_USE_AVX512)
#define TORIFUDA_CPU(symbol) symbol##_avx512
#else
#if defined(__AVX512F__)
#error "AVX-512 enabled in the AVX2 backend"
#endif
#define TORIFUDA_CPU(symbol) symbol##_avx2
#endif

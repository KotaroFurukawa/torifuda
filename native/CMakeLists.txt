cmake_minimum_required(VERSION 3.24)
project(torifuda LANGUAGES CXX CUDA)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CUDA_STANDARD 17)
if(NOT CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA" OR
   NOT CMAKE_CUDA_COMPILER_VERSION VERSION_EQUAL "12.6.85" OR
   NOT CMAKE_CUDA_ARCHITECTURES STREQUAL "86-real" OR
   NOT CMAKE_BUILD_TYPE STREQUAL "Release" OR
   NOT IS_ABSOLUTE "${TORIFUDA_CUDART}" OR NOT EXISTS "${TORIFUDA_CUDART}")
    message(FATAL_ERROR "Use torifuda build with CUDA Toolkit 12.6.3 and Torch cu126")
endif()
file(REAL_PATH "${CMAKE_CUDA_COMPILER}" compiler)
file(REAL_PATH "${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES}" headers)
file(REAL_PATH "${TORIFUDA_CUDART}" runtime)
file(WRITE "${CMAKE_BINARY_DIR}/cuda-selection" "${compiler}\n${headers}\n${runtime}\n")
# CMake's Shared mode links -lcudart. The wheel only supplies the versioned DSO.
file(MAKE_DIRECTORY "${CMAKE_BINARY_DIR}/runtime")
file(CREATE_LINK "${runtime}" "${CMAKE_BINARY_DIR}/runtime/libcudart.so" SYMBOLIC)
set(STRATA_GEOMETRY q4_lite CACHE STRING "" FORCE)
if(NOT IS_ABSOLUTE "${STRATA_SOURCE}")
    message(FATAL_ERROR "Use torifuda build to select a verified Strata checkout")
endif()
string(LENGTH "${TORIFUDA_BUILD_ID}" id_length)
if(NOT id_length EQUAL 64 OR NOT TORIFUDA_BUILD_ID MATCHES "^[0-9a-f]+$")
    message(FATAL_ERROR "Use torifuda build to identify the native inputs")
endif()
set_source_files_properties(identity.cpp PROPERTIES COMPILE_DEFINITIONS
    "TORIFUDA_BUILD_ID=\"${TORIFUDA_BUILD_ID}\"")
set(engine_root "${STRATA_SOURCE}/engine")
include(${engine_root}/cmake/strata_geometry.cmake)
include(${engine_root}/src/q4lite/q4_mixer_sources.cmake)
set(q4 ${engine_root}/src/q4lite)
add_library(torifuda SHARED identity.cpp bridge.cu short.cu unpack.cu ${Q4_MIXER_KERNELS}
    ${q4}/q4_ple.cpp ${q4}/q4_glue.cu ${q4}/q4_qsa_bw.cu
    ${q4}/q4_sealkv_bw.cu ${q4}/q4_qsa_tc_bw.cu
    ${engine_root}/src/ling32/ling32_kernels.cu
    ${engine_root}/src/ling32/ling32_layers.cu ${engine_root}/src/kernels/cuda/mla_latent_attn.cu)
target_include_directories(torifuda PRIVATE ${engine_root}/include ${engine_root}/third_party/ggml
    ${q4} ${engine_root}/src/ling32)
target_compile_definitions(torifuda PRIVATE ${Q4_MIXER_DEFS})
target_compile_options(torifuda PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>)
set_source_files_properties(${Q4_MIXER_FASTMATH} PROPERTIES COMPILE_OPTIONS "--use_fast_math")
set_target_properties(torifuda PROPERTIES CUDA_RUNTIME_LIBRARY Shared SKIP_BUILD_RPATH TRUE)
target_link_directories(torifuda BEFORE PRIVATE "${CMAKE_BINARY_DIR}/runtime")
target_link_options(torifuda PRIVATE -Wl,--no-undefined -Wl,-Map,cuda.map)
# Keep shared entry points, initializers and CUDA host objects at the baseline.
target_compile_options(torifuda PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-march=x86-64>
    $<$<COMPILE_LANGUAGE:CXX>:-mno-avx512f>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-march=x86-64,-mno-avx512f>)
add_library(torifuda_host SHARED identity.cpp host.cpp)
target_compile_options(torifuda_host PRIVATE -march=x86-64 -mno-avx512f -fopenmp -fno-lto)

function(cpu_variant isa)
    add_library(${isa} OBJECT stage.cpp cpu.cpp)
    set_target_properties(${isa} PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_compile_options(${isa} PRIVATE -march=x86-64 -mavx2 -mfma -fopenmp -fno-lto -fno-fast-math ${ARGN})
    target_sources(torifuda_host PRIVATE $<TARGET_OBJECTS:${isa}>)
endfunction()
cpu_variant(avx2 -mno-avx512f)
option(TORIFUDA_AVX512 "Also build the AVX-512 backend" OFF)
if(TORIFUDA_AVX512)
    cpu_variant(avx512 -mavx512f -mavx512bw -mavx512cd -mavx512dq -mavx512vl)
    target_compile_definitions(avx512 PRIVATE TORIFUDA_USE_AVX512)
endif()
target_link_libraries(torifuda_host PRIVATE gomp)

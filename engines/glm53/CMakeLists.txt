# Speedy engine part `glm53` (GLM-5.3-Flash, arch glm5-next): Project Maya's GLM engine, vendored from
# github.com/mw00/project-maya f509cbac, v1.2.11 + PRs #1666 #1667 #1664 #1662 (MIT, see LICENSE in this directory). TRIMMED copy of Maya's CMakeLists.txt:
# only the chain of the GLM executable (maya_core/kernels/kernels_cpu/engine/prefill/spec/mmq + glm_dsa fragments);
# the other Maya engines, HIP/SYCL/Metal and the parity/test targets are removed. The executable is speedy-glm53
# (was maya); with -DSPEEDY_ONE_PART=glm53 (engines/one) it becomes the one-engine part (entry speedy_entry_glm53).

# Maya engine - top-level build (P1.S1).
#
# Targets (phase-1 Ă‚Â§P1.S1): `maya_artifact` (no CUDA dependency), `tests`.  `maya_plan` and the C++
# `strata-pack` are added when their sources exist - a target with no sources would make the build graph
# claim something the tree does not have, which is worse than an absent target.
#
# CUDA targets arrive in Phase 2.  The kernels need sm_80 or newer (tf32 mma, bf16 math) and the guard
# below refuses anything older: silently building for a pre-Ampere arch would produce a binary that runs
# and is wrong about its own performance, which is the worst of both outcomes.
cmake_minimum_required(VERSION 3.24)
project(maya VERSION 0.1.27 LANGUAGES CXX)

# the older -DSPEEDY_X spelling of the build options still works (as MAYA_X, with a deprecation note)
include(${CMAKE_CURRENT_LIST_DIR}/cmake/maya_old_names.cmake)
add_compile_definitions(MAYA_VERSION="${PROJECT_VERSION}")
# issue #31: release builds keep a PDB beside the exe (not shipped in it), so a minidump from a stalled engine can
# be read back to the exact source line
if(MSVC AND CMAKE_BUILD_TYPE STREQUAL "Release")
  add_compile_options($<$<COMPILE_LANGUAGE:CXX>:/Zi>)
  add_link_options(/DEBUG /OPT:REF /OPT:ICF)
endif()

# The prebuilt release (setup.py downloads it, so users need no compiler): ggml's CPU backend for any AVX2 CPU
# instead of this machine's (Speedy's own AVX-512 kernels are per-file and chosen at run time either way), and
# the MSVC runtime linked in, so no Visual C++ redistributable is needed.
option(MAYA_PORTABLE "build for other PCs: AVX2 baseline, static MSVC runtime" OFF)
if(MAYA_PORTABLE AND MSVC)
  set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded")
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# x86 gets the AVX-512/AVX2 expert kernels; other architectures (aarch64: DGX Spark / Grace) take the
# portable fallbacks and ggml-cpu's own NEON dot products for the native packs.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|amd64|i.86")
  set(MAYA_CPU_X86 ON)
else()
  set(MAYA_CPU_X86 OFF)
endif()
# The non-x86 branch below is not ARM-only: Power (ppc64le, IBM AC922) also takes the portable helpers, but its
# ggml-cpu flags are not ARM's (-march=armv8.6-a is rejected by GCC on POWER).
if(CMAKE_SYSTEM_PROCESSOR MATCHES "ppc64|powerpc|power")
  set(MAYA_CPU_PPC64 ON)
else()
  set(MAYA_CPU_PPC64 OFF)
endif()
if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64|ARM64")
  set(MAYA_CPU_ARM64 ON)
else()
  set(MAYA_CPU_ARM64 OFF)
endif()
if(NOT MAYA_CPU_X86 AND NOT MSVC)
  # ggml-cpu's reference sums must not be re-associated by the compiler (parity with the x86 kernels' order).
  add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-ffp-contract=off>)
endif()
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

option(MAYA_ENABLE_CUDA "Build the CUDA targets (Phase 2+)" OFF)
# The test suite and the micro benchmarks live in tests/ and bench/micro/, which the published source leaves out.
set(_maya_tests_default OFF)
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/tests/CMakeLists.txt AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/bench/micro)
  set(_maya_tests_default ON)
endif()
option(MAYA_BUILD_TESTS "Build the test suite" ${_maya_tests_default})
option(MAYA_WERROR "Treat compiler warnings as errors" OFF)

# Apple Silicon: maya-metal (GLM-5.3-Flash through ggml's Metal backend, cmake/metal_backend.cmake) and nothing else
option(DS4_CUDA_PEER_AR "DeepSeek TP2: build the exact peer-VRAM prompt all-reduce on CUDA (run time: MAYA_DS4_HIP_PEER_AR)" ON)
if(DS4_CUDA_PEER_AR)
  add_compile_definitions(DS4_CUDA_PEER_AR=1)
endif()
if(MAYA_ENABLE_CUDA)
  # The default has to be set BEFORE enable_language(CUDA): that call fills CMAKE_CUDA_ARCHITECTURES with nvcc's own
  # default (sm_75 on CUDA 13) when it is unset, so a check after it never fires. A plain `cmake -S . -B build`
  # then built for sm_75 without a word, and on an RTX 3090 (sm_86) that build loaded and answered short chats but
  # gave wrong answers past a couple of thousand tokens of context.
  # The default is `native`: the GPUs of the building PC (cards below compute capability 6.0 are left out below).
  # A named architecture or a CUDAARCHS environment variable (CMake's own way, read by enable_language) is kept.
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND "$ENV{CUDAARCHS}" STREQUAL "")
    set(CMAKE_CUDA_ARCHITECTURES native CACHE STRING "CUDA architectures" FORCE)
  endif()
  enable_language(CUDA)
  # `enable_language(CUDA)` gives the .cu compile rules but NOT the imported targets, so `CUDA::cudart` has to
  # be brought in explicitly for the host-side tests that call cudaMalloc themselves.
  find_package(CUDAToolkit REQUIRED)
  # "native" builds for every GPU in the PC that CUDA_VISIBLE_DEVICES leaves visible - at configure time and again at
  # build time (nvcc -arch=native), so a display card beside the GPUs (a Quadro P400 or a GTX 1060 next to V100s, sm_61)
  # was compiled for too and could stop the build (#56). It becomes the list of those cards' own architectures here:
  # below sm_60 is left out, and so is Pascal when a Volta or newer card is there (a Pascal-only PC keeps it:
  # experimental); none left is an error that says why. The cache keeps "native", so a later configure looks again.
  if(CMAKE_CUDA_ARCHITECTURES MATCHES "native" AND CMAKE_CUDA_ARCHITECTURES_NATIVE)
    set(_found)
    foreach(_a IN LISTS CMAKE_CUDA_ARCHITECTURES_NATIVE)
      string(REGEX REPLACE "-.*$" "" _base "${_a}")
      if(_base MATCHES "^[0-9]+$")
        list(APPEND _found "${_base}")
      endif()
    endforeach()
    list(REMOVE_DUPLICATES _found)
    set(_volta OFF)
    foreach(_base IN LISTS _found)
      if(NOT _base LESS 70)
        set(_volta ON)
      endif()
    endforeach()
    set(_kept)
    set(_left)
    foreach(_base IN LISTS _found)
      if(_base LESS 60 OR (_volta AND _base LESS 70))
        list(APPEND _left "sm_${_base}")
      else()
        list(APPEND _kept "${_base}")
      endif()
    endforeach()
    if(NOT _kept)
      message(FATAL_ERROR
        "CMAKE_CUDA_ARCHITECTURES=native, but none of this PC's GPUs (${CMAKE_CUDA_ARCHITECTURES_NATIVE}) is one Maya "
        "builds for (compute capability 6.0 or newer): name the architecture, e.g. -DCMAKE_CUDA_ARCHITECTURES=70.")
    endif()
    if(_left)
      list(JOIN _left ", " _left_s)
      message(STATUS "Maya: CMAKE_CUDA_ARCHITECTURES=native left out ${_left_s} (a display card beside the GPUs)")
    endif()
    set(CMAKE_CUDA_ARCHITECTURES "${_kept}")
  endif()
  foreach(_a IN LISTS CMAKE_CUDA_ARCHITECTURES)
    string(REGEX REPLACE "-.*$" "" _base "${_a}")     # 120-real / 120-virtual are still 120
    # Developed on sm_120 (RTX 50) and Volta (sm_70: GLM, maya-ds4 and maya-mm3 run on V100s); GLM also builds for
    # Pascal (sm_6x, experimental - maya.py's MIN_CC).  Below sm_60 is refused.  maya-mm3 is built for sm_70 and
    # newer only (its kernels take more than Pascal's 4 KB of parameters: _mm3_archs below).
    if(_base STREQUAL "native" OR _base STREQUAL "all" OR _base STREQUAL "all-major")
      continue()
    endif()
    if(_base LESS 60)
      message(FATAL_ERROR
        "Maya needs an NVIDIA GPU of compute capability 6.0 or newer (Pascal experimental, Volta / V100 and the "
        "RTX 20 / 30 / 40 / 50 series), but CMAKE_CUDA_ARCHITECTURES is '${CMAKE_CUDA_ARCHITECTURES}'.")
    endif()
  endforeach()
  message(STATUS "Maya: CUDA enabled, arch ${CMAKE_CUDA_ARCHITECTURES}")
  # Pascal (sm_6x - a "native" build on a Tesla P40, as maya.py's arch_setting() asks for below sm_75): GP102 / GP104
  # cache global loads in L2 only unless the code is compiled to cache them in L1 as well, and the decode's GEMVs - many
  # small loads of weights, scales and the q8_1 activations every warp of a block reads - starve there (Maya-L's Q6_K
  # dense GEMV ran at a quarter of a P40's bandwidth or less).  -dlcm=ca caches them in L1, as Volta and newer do by
  # default: two P40s, decode 9.7 -> 16.9 tok/s with Maya-L and 9.4 -> 28.0 with Maya-S24, the same answers (#212).
  # A build for sm_70 and newer only is unchanged.
  set(_maya_archs "${CMAKE_CUDA_ARCHITECTURES}")
  if(_maya_archs MATCHES "native")
    set(_maya_archs "${CMAKE_CUDA_ARCHITECTURES_NATIVE}")
  endif()
  foreach(_a IN LISTS _maya_archs)
    string(REGEX REPLACE "-.*$" "" _base "${_a}")
    if(_base MATCHES "^6[0-9]$")
      string(APPEND CMAKE_CUDA_FLAGS " -Xptxas -dlcm=ca")
      message(STATUS "Maya: Pascal (sm_${_base}): global loads cached in L1 (-Xptxas -dlcm=ca)")
      break()
    endif()
  endforeach()
  # CMake links CUDA code with the static runtime (CMAKE_CUDA_RUNTIME_LIBRARY's default); on Windows the same runtime
  # must be named here too - MSVC's linker refuses cudart_static.lib and cudart.lib (the DLL's) in one program,
  # where Linux's takes the first of the duplicates
  if(WIN32)
    set(_maya_gpu_runtime_target CUDA::cudart_static)
  else()
    set(_maya_gpu_runtime_target CUDA::cudart)
  endif()
  set(_maya_gpu_blas_target CUDA::cublas)
  set(_maya_gpu_include_directories ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
elseif(MAYA_ENABLE_HIP)
  set(_maya_gpu_runtime_target maya_hip_runtime)
  set(_maya_gpu_blas_target roc::hipblas)
  set(_maya_gpu_include_directories ${MAYA_HIP_COMPAT_INCLUDE_DIR})
endif()

# Warnings live on an INTERFACE target the project's own code links, NOT in add_compile_options: applied
# globally they would also hit FetchContent'd Catch2, whose -W4 warnings are not this project's to fix and
# whose /WX failures would be indistinguishable from our own.
#
# Every flag is guarded by COMPILE_LANGUAGE:CXX.  Without that guard nvcc receives bare `/W4 /utf-8` and dies
# with "A single input file is required for a non-link phase" - it parses them as inputs rather than host
# flags.  Host flags for CUDA must go through -Xcompiler, which is what COMPILE_LANGUAGE:CUDA does below.
add_library(maya_warnings INTERFACE)
target_compile_options(maya_warnings INTERFACE
  $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:MSVC>>:/W4>
  $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:MSVC>>:/utf-8>
  $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<CXX_COMPILER_ID:MSVC>>>:-Wall>
  $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<CXX_COMPILER_ID:MSVC>>>:-Wextra>
  $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CXX_COMPILER_ID:MSVC>>:-Xcompiler=/W4>
  $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CXX_COMPILER_ID:MSVC>>:-Xcompiler=/utf-8>
  $<$<COMPILE_LANGUAGE:HIP>:-Wall>
  $<$<COMPILE_LANGUAGE:HIP>:-Wextra>)
if(MAYA_WERROR)
  target_compile_options(maya_warnings INTERFACE
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:MSVC>>:/WX>
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<CXX_COMPILER_ID:MSVC>>>:-Werror>
    $<$<COMPILE_LANGUAGE:HIP>:-Werror>)
endif()

# ---- maya_artifact -------------------------------------------------------
# Header-only, and that is a deliberate property rather than an unfinished split: the GGUF reader and the
# scalar dequantizers hold no state worth hiding, and a header-only boundary cannot introduce a
# duplicate-symbol or missing-declaration bug into code that is already validated against the real artifact.
add_library(maya_artifact INTERFACE)
target_include_directories(maya_artifact INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(maya_artifact INTERFACE maya_warnings)

add_executable(speedy-gguf src/artifact/gguf_reader.cpp)
target_link_libraries(speedy-gguf PRIVATE maya_artifact)

add_executable(speedy-dequant src/artifact/dequant.cpp)
target_link_libraries(speedy-dequant PRIVATE maya_artifact)
# this file is now nothing but the CLI entry point, and its inherited guard spells that as a "selftest"
target_compile_definitions(speedy-dequant PRIVATE MAYA_DEQUANT_SELFTEST)

# ---- maya_plan ----------------------------------------------------------
# Also header-only.  A "planner" that hides state would be one whose decision is not inspectable, and the
# whole point of P1.S9 is that the decision is arithmetic you can check by hand.
add_library(maya_plan INTERFACE)
target_include_directories(maya_plan INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(maya_plan INTERFACE maya_warnings)

add_executable(speedy-plan src/plan/plan_main.cpp)
target_link_libraries(speedy-plan PRIVATE maya_plan)

# ---- maya_core (GPU runtime) ---------------------------------------------
# Only built when a GPU backend is on, so the Phase 1 targets keep working without a toolkit.
if(MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP)
  add_library(maya_core STATIC src/core/device.cu src/core/pinned.cu src/platform/memory.cpp src/core/graph.cpp src/core/weights.cpp
                               src/core/layout.cpp)
  target_include_directories(maya_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
  # The selected runtime is PUBLIC because graph.cpp is a HOST translation unit that calls cudaGraphLaunch and
  # cudaEventQuery: the .cu sources get cudart through the CUDA language rules, a .cpp does not, and the
  # linker error ("unresolved external symbol cudaGraphInstantiate") names the function rather than the cause.
  target_link_libraries(maya_core PUBLIC maya_plan maya_warnings ${_maya_gpu_runtime_target})

  add_executable(speedy-device src/core/device_main.cpp)
  target_link_libraries(speedy-device PRIVATE maya_core)

  add_executable(speedy-load src/core/load_main.cpp)
  target_link_libraries(speedy-load PRIVATE maya_core maya_kernels)

  add_executable(speedy-concurrent src/core/concurrent_main.cpp)
  target_include_directories(speedy-concurrent PRIVATE ${_maya_gpu_include_directories})
  target_link_libraries(speedy-concurrent PRIVATE maya_core maya_kernels ${_maya_gpu_runtime_target})

  add_executable(speedy-overlap src/core/overlap_main.cpp)
  # a .cpp that calls cudaMemcpyAsync itself needs the toolkit headers and cudart explicitly
  target_include_directories(speedy-overlap PRIVATE ${_maya_gpu_include_directories})
  target_link_libraries(speedy-overlap PRIVATE maya_core maya_kernels ${_maya_gpu_runtime_target})

  # The load test needs the 34 GB artifact, so it is registered ONLY where that artifact exists.  A test that
  # silently skips is a test that stops running; an absent registration is visible in the configure output.
  if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/pack/full/experts.bin)
    add_test(NAME expert_arena_load
             COMMAND speedy-load --file ${CMAKE_CURRENT_SOURCE_DIR}/pack/full/experts.bin --layers 1)
    set_tests_properties(expert_arena_load PROPERTIES PASS_REGULAR_EXPRESSION "per-layer checksums")
  else()
    message(STATUS "maya: pack/full/experts.bin absent - the expert arena load test is NOT registered")
  endif()

  # ---- maya_kernels (P2.S2) ----
  # Naive first, each with a parity test against a reference that was itself validated against ggml.  The
  # kernels link `maya_artifact` for the scalar dequantizers, because using the VALIDATED scalar path as the
  # reference is the whole point - a kernel checked against another copy of itself proves nothing.
  add_library(maya_kernels STATIC src/kernels/cuda/dequant_s2.cu src/kernels/cuda/s2_gemv.cu
                          src/kernels/cuda/s_gemv.cu
                          src/kernels/cuda/s2_gemv_quads.cu
                          src/kernels/cuda/s2_gemv_fast.cu
                          src/kernels/cuda/router_top10.cu
                          src/kernels/cuda/router_sigmoid.cu
                          src/kernels/cuda/quantize_act.cu
                          src/kernels/cuda/rope.cu
                          src/kernels/cuda/sampler.cu
                          src/kernels/cuda/s2_gemv_q8.cu
    src/kernels/cuda/s2_expert_grouped.cu
                          src/kernels/cuda/shared_expert.cu
                          src/kernels/cuda/gr.cu
                          src/kernels/cuda/gdn.cu
                          src/kernels/cuda/glm_hc.cu
                          src/kernels/cuda/glm_kda.cu
                          src/kernels/cuda/glm_ffn.cu
                          src/kernels/cuda/glm_dsa.cu
                          src/kernels/cuda/qsa.cu
                          src/kernels/cuda/elementwise.cu
                          src/kernels/cuda/bf16_gemv.cu
                          src/kernels/cuda/native_mmvq.cu
                          src/kernels/cuda/native_bf16.cu
                          src/kernels/cuda/native_gr_norm.cu
                          src/kernels/cuda/native_moe.cu
                          src/kernels/cuda/native_gdn.cu
                          src/kernels/cuda/native_gr_postops.cu
                          src/kernels/cuda/native_router.cu
                          src/kernels/cuda/native_gdn_preprocess.cu
                          src/kernels/cuda/native_qsa.cu
                          src/kernels/cuda/native_rope.cu
                          src/kernels/cuda/native_ple_postops.cu
                          src/kernels/cuda/native_flash_attn.cu
                          src/kernels/cuda/native_qsa_indexer.cu
                          src/kernels/cuda/native_qsa_score.cu
                          src/kernels/cuda/ple.cu
                          src/kernels/cuda/kv_q8.cu
                          src/kernels/cuda/kv_stream.cu
                          src/kernels/cuda/kv_q4.cu
                          src/kernels/cuda/fused_gr.cu
                          src/kernels/cuda/cvec.cu
                          src/kernels/cuda/qsa_decode_attn.cu
                          src/kernels/cuda/qsa_prompt_attn.cu
                          src/kernels/cuda/fused_gdn.cu
                          src/kernels/cuda/dequant_bf16.cu
                          src/kernels/cuda/qsa_select.cu
                          src/kernels/cuda/verify_kernels.cu
                          src/kernels/cuda/iq_kernels.cu
                          src/kernels/cuda/glm_fast.cu
                          src/kernels/cuda/glm_batch.cu
                          src/kernels/cuda/exl3.cu
                          src/kernels/cuda/exl3_legacy.cu
                          src/kernels/cuda/glm_kv_stream.cu
                          src/kernels/ngram.cpp
                          src/ngram/ple_reader.cpp
                          src/platform/direct_file.cpp)
  target_link_libraries(maya_kernels PUBLIC maya_core maya_artifact)
  if(MAYA_BUILD_TESTS AND (MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP))
    add_executable(glm_layer_graph_test tests/glm_layer_graph_test.cu)
    target_link_libraries(glm_layer_graph_test PRIVATE maya_kernels ${_maya_gpu_runtime_target})
    add_test(NAME glm_layer_graph_test COMMAND glm_layer_graph_test)
    set_tests_properties(glm_layer_graph_test PROPERTIES TIMEOUT 60)
    # the EXL3 kernels against the scalar CPU reference (random matrices, no model)
    add_executable(exl3_test tests/exl3_test.cu)
    target_link_libraries(exl3_test PRIVATE maya_kernels maya_kernels_cpu ${_maya_gpu_runtime_target})
    add_test(NAME exl3_test COMMAND exl3_test)
    set_tests_properties(exl3_test PROPERTIES TIMEOUT 120)
    if(MAYA_ENABLE_HIP)
      # exl3_test exercises the default. Check explicit enable and rollback too, including mixed-row fallback.
      add_test(NAME exl3_mv1_test COMMAND ${CMAKE_COMMAND} -E env DS4_EXL3_MV1=1 $<TARGET_FILE:exl3_test>)
      add_test(NAME exl3_mv_generic_test COMMAND ${CMAKE_COMMAND} -E env DS4_EXL3_MV1=0 $<TARGET_FILE:exl3_test>)
      set_tests_properties(exl3_mv1_test exl3_mv_generic_test PROPERTIES TIMEOUT 120)
    endif()
    if(NOT MAYA_ENABLE_HIP)
      # v1.1.8's kernels with the FP32 weight decode (MAYA_GLM_EXL3_DECODE=legacy-f32): every case as with the FP16
      # decode; and the legacy cases' outputs (exl3_test --dump-legacy) bit for bit the FP16 decode's.  The FP32 decode
      # is built for sm_6x only: on sm_70+ legacy-f32 runs the FP16 kernels, which these check too.  The bits test writes
      # its dumps to a directory of its own under exl3_dump (removed when it passes): runs at once do not collide
      add_test(NAME exl3_legacy_f32_test
               COMMAND ${CMAKE_COMMAND} -E env MAYA_GLM_EXL3_DECODE=legacy-f32 $<TARGET_FILE:exl3_test>)
      add_test(NAME exl3_legacy_f32_bits
               COMMAND ${CMAKE_COMMAND} -DEXE=$<TARGET_FILE:exl3_test> -DOUT=${CMAKE_CURRENT_BINARY_DIR}/exl3_dump
                       -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/exl3_dump_compare.cmake)
      set_tests_properties(exl3_legacy_f32_test PROPERTIES TIMEOUT 120)
      set_tests_properties(exl3_legacy_f32_bits PROPERTIES TIMEOUT 300)
    endif()
    # the same decoders against exllamav3 itself (tools/exl3_exllamav3_fixture.py's tiles): the same bits
    add_test(NAME exl3_exllamav3 COMMAND exl3_test --exllamav3 ${CMAKE_CURRENT_SOURCE_DIR}/data/exl3-exllamav3)
    set_tests_properties(exl3_exllamav3 PROPERTIES TIMEOUT 60)
  endif()
  # the batched rows' MoE pieces (the fused wait / fetch, the rows' CPU-lane waits, a group's experts each once)
  # against the per-row kernels (random Q8_0 experts, no model)
  if(MAYA_BUILD_TESTS AND MAYA_ENABLE_CUDA)
    add_executable(glm_moe_rows_test tests/glm_moe_rows_test.cu)
    target_link_libraries(glm_moe_rows_test PRIVATE maya_kernels ${_maya_gpu_runtime_target})
    add_test(NAME glm_moe_rows_test COMMAND glm_moe_rows_test)
    set_tests_properties(glm_moe_rows_test PROPERTIES TIMEOUT 60)
  endif()
  # the batched rows' one-launch kernels (hc_rows, kda_layers over the rows, mv_nt) against the per-row kernels, bitwise
  # (random inputs, no model)
  if(MAYA_BUILD_TESTS AND MAYA_ENABLE_CUDA)
    add_executable(glm_rows_kernels_test tests/glm_rows_kernels_test.cu)
    target_link_libraries(glm_rows_kernels_test PRIVATE maya_kernels ${_maya_gpu_runtime_target})
    add_test(NAME glm_rows_kernels_test COMMAND glm_rows_kernels_test)
    set_tests_properties(glm_rows_kernels_test PROPERTIES TIMEOUT 120)
    # the rows' DSA attention in one launch (MAYA_GLM_ROWS_ATTN) against mla() a row, resident and streamed caches
    add_executable(glm_rows_attn_test tests/glm_rows_attn_test.cu)
    target_link_libraries(glm_rows_attn_test PRIVATE maya_kernels ${_maya_gpu_runtime_target})
    add_test(NAME glm_rows_attn_test COMMAND glm_rows_attn_test)
    set_tests_properties(glm_rows_attn_test PROPERTIES TIMEOUT 300)
  endif()
  # the INT8 latent records' FP16 reads against the plain conversion, every code x every scale (GPU, no model)
  if(MAYA_BUILD_TESTS)
    add_executable(glm_lat8_test tests/glm_lat8_test.cu)
    target_link_libraries(glm_lat8_test PRIVATE ${_maya_gpu_runtime_target})
    add_test(NAME glm_lat8_test COMMAND glm_lat8_test)
    set_tests_properties(glm_lat8_test PROPERTIES TIMEOUT 60)
  endif()
  # __dp4a as the kernels see it (sm_60: kernels/dp4a.hpp's vmad fallback) against the byte-wise form (GPU, no model)
  if(MAYA_BUILD_TESTS AND MAYA_ENABLE_CUDA)
    add_executable(dp4a_sm60_test tests/dp4a_sm60_test.cu)
    target_link_libraries(dp4a_sm60_test PRIVATE ${_maya_gpu_runtime_target})
    add_test(NAME dp4a_sm60_test COMMAND dp4a_sm60_test)
    set_tests_properties(dp4a_sm60_test PROPERTIES TIMEOUT 60)
  endif()
  # perf-review D-1: the tensor-core prompt attention vs the FP32 kernel and FP64 (GPU, synthetic, no model); with
  # the tests, or alone with -DMAYA_PARITY_PROMPT_ATTN=ON
  if(MAYA_BUILD_TESTS OR MAYA_PARITY_PROMPT_ATTN)
    add_executable(qsa_prompt_attn_parity src/kernels/qsa_prompt_attn_parity.cpp)
    target_include_directories(qsa_prompt_attn_parity PRIVATE ${_maya_gpu_include_directories})
    target_link_libraries(qsa_prompt_attn_parity PRIVATE maya_kernels ${_maya_gpu_runtime_target})
  endif()
  # the Volta grouped-WMMA prompt experts (MAYA_PF_WMMA) against a double reference over the same FP16 weights
  # (GPU, synthetic, no model); skips with 77 below sm_70
  if(MAYA_BUILD_TESTS AND MAYA_ENABLE_CUDA)
    add_executable(pf_wmma_parity src/kernels/pf_wmma_parity.cpp)
    target_include_directories(pf_wmma_parity PRIVATE ${_maya_gpu_include_directories})
    target_link_libraries(pf_wmma_parity PRIVATE maya_kernels ${_maya_gpu_runtime_target})
    add_test(NAME pf_wmma_parity COMMAND pf_wmma_parity)
    # (its double reference is the long part: ~1 min on a 3 GHz desktop CPU since it reads the FP16 values once;
    # the bound leaves room for a slower CPU under ctest -j)
    set_tests_properties(pf_wmma_parity PROPERTIES TIMEOUT 600 SKIP_RETURN_CODE 77)
  endif()
  # plan v0.3 P6: llama.cpp's block layouts and codebook grids for the i-quant formats (MIT, third_party/ggml)
  target_include_directories(maya_kernels PRIVATE third_party/ggml)
  # Match the pinned llama.cpp CUDA arithmetic contract for this adapter only.
  if(MAYA_ENABLE_CUDA)
    set_source_files_properties(src/kernels/cuda/native_mmvq.cu src/kernels/cuda/native_bf16.cu
      src/kernels/cuda/native_gr_norm.cu
      src/kernels/cuda/native_moe.cu
      src/kernels/cuda/native_gdn.cu
      src/kernels/cuda/native_gr_postops.cu
      src/kernels/cuda/native_router.cu
      src/kernels/cuda/native_gdn_preprocess.cu
      src/kernels/cuda/native_qsa.cu
      src/kernels/cuda/native_rope.cu
      src/kernels/cuda/native_ple_postops.cu
      src/kernels/cuda/native_flash_attn.cu
      src/kernels/cuda/native_qsa_indexer.cu
      src/kernels/cuda/native_qsa_score.cu
      PROPERTIES COMPILE_OPTIONS "--use_fast_math")
  elseif(MAYA_ENABLE_HIP)
    # Keep Q8_K's multiply and magic-bias rounding as separate FP32 operations on HIP; contraction to an
    # FMA changes tie results. The embedding gather also relies on separately rounded operations.
    set_source_files_properties(src/kernels/cuda/elementwise.cu src/kernels/cuda/quantize_act.cu
      PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
    # EXL3: multiply-adds fused where the source writes them, not after inlining - otherwise a kernel's rounding
    # depends on where the compiler inlined its GEMV, and a verify window's bits stop matching the token path's
    set_source_files_properties(src/kernels/cuda/exl3.cu PROPERTIES COMPILE_OPTIONS "-ffp-contract=on")
  endif()

  set(MAYA_ORACLE_SOURCE_DIR "" CACHE PATH "Pinned llama.cpp source for independent CUDA parity tests")
  set(MAYA_ORACLE_BUILD_DIR "" CACHE PATH "Matching existing shared llama.cpp build")
  # This oracle is a CUDA ggml build; do not pull CUDA libraries into a HIP build.
  if(MAYA_ENABLE_CUDA AND MAYA_ORACLE_SOURCE_DIR AND MAYA_ORACLE_BUILD_DIR)
    foreach(parity IN ITEMS native_mmvq native_bf16 native_shared native_gr_norm native_moe native_gdn native_gr_postops native_router native_gdn_preprocess native_gdn_pipeline native_qsa native_rope native_ple_postops native_flash_attn native_qsa_indexer native_qsa_score)
    add_executable(${parity}_parity bench/micro/${parity}_parity.cpp)
    target_include_directories(${parity}_parity PRIVATE
      "${MAYA_ORACLE_SOURCE_DIR}/ggml/include" ${_maya_gpu_include_directories})
    target_compile_definitions(${parity}_parity PRIVATE GGML_SHARED GGML_BACKEND_SHARED)
    target_link_libraries(${parity}_parity PRIVATE maya_kernels ${_maya_gpu_runtime_target})
    foreach(component IN ITEMS ggml ggml-base ggml-cpu ggml-cuda)
      string(REPLACE "-" "_" variable "MAYA_ORACLE_${component}")
      find_library(${variable} NAMES ${component} PATHS
        "${MAYA_ORACLE_BUILD_DIR}/ggml/src" "${MAYA_ORACLE_BUILD_DIR}/ggml/src/${component}"
        "${MAYA_ORACLE_BUILD_DIR}/bin" NO_DEFAULT_PATH REQUIRED)
      target_link_libraries(${parity}_parity PRIVATE "${${variable}}")
    endforeach()
    add_test(NAME ${parity}_parity COMMAND ${parity}_parity --selftest)
    if(WIN32)
      set_tests_properties(${parity}_parity PROPERTIES
        ENVIRONMENT_MODIFICATION "PATH=path_list_prepend:${MAYA_ORACLE_BUILD_DIR}/bin")
    endif()
    endforeach()
  endif()

  # ---- maya_engine (P2.S5) -----------------------------------------------------
  # The COMPOSED layer lives here and not in `maya_core`, because it calls kernels and `maya_kernels`
  # already links `maya_core` - putting `gdn_layer` in core would make the two mutually dependent.  A third
  # library is the honest shape of the dependency graph: core knows about devices and weights, kernels know
  # about arithmetic, and this one knows the ORDER the arithmetic happens in.
  add_library(maya_engine STATIC src/core/layer.cpp src/core/session.cpp src/core/expert_source.cpp src/core/remote_experts.cpp src/core/glm_helper_link.cpp
    src/core/expert_cache.cpp src/core/native_head.cpp src/core/native_dense.cpp src/core/verify.cpp src/core/mtp.cpp
    src/core/glm_model.cu src/core/glm_fast_path.cu src/core/glm_prefill.cu src/core/glm_multi.cu src/core/glm_rows.cu
    src/core/glm_window.cu src/core/glm_dflash.cu src/core/glm_mtp.cu src/core/glm_mtp_rows.cu src/core/glm_ablate.cu
    src/core/glm_tp.cu)
  target_include_directories(maya_engine PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(maya_engine PUBLIC maya_core maya_kernels maya_kernels_cpu ${_maya_gpu_runtime_target})
  if(WIN32 AND MAYA_ENABLE_CUDA)
    target_link_libraries(maya_engine PRIVATE dxgi)
  endif()
  if(MAYA_BUILD_TESTS AND (MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP))
    # the DFlash2 drafter against a CPU float forward of the same GGUF (glm_dflash_test <draft.gguf>; needs a GPU)
    add_executable(glm_dflash_test tests/glm_dflash_test.cu)
    target_include_directories(glm_dflash_test PRIVATE ${_maya_gpu_include_directories})
    target_link_libraries(glm_dflash_test PRIVATE maya_engine ${_maya_gpu_runtime_target})
    # (maya_prefill after maya_engine, as the engines link: on HIP glm_prefill.cu uses its Gemm - #355)
    if(MAYA_ENABLE_HIP)
      target_link_libraries(glm_dflash_test PRIVATE maya_prefill)
    endif()
    # --ablate on the GLM engine (src/core/glm_ablate.hpp): the projection against a CPU reference, the runs of a
    # step's rows against one launch, untouched rows untouched (a few MB of GPU; none: skipped, exit 77)
    add_executable(glm_ablate_test tests/glm_ablate_test.cu)
    target_include_directories(glm_ablate_test PRIVATE ${_maya_gpu_include_directories})
    target_link_libraries(glm_ablate_test PRIVATE maya_engine ${_maya_gpu_runtime_target})
    if(MAYA_ENABLE_HIP)
      target_link_libraries(glm_ablate_test PRIVATE maya_prefill)
    endif()
    add_test(NAME glm_ablate_test COMMAND glm_ablate_test)
    set_tests_properties(glm_ablate_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
  endif()
  if(MAYA_BUILD_TESTS AND MAYA_ENABLE_CUDA)
    # the fast path's multi-column GEMV: every column against the single-column call, and its time (needs a GPU)
    # (AMD builds its own glm_mv_bench from tests/hip/)
    add_executable(glm_mv_bench tests/glm_mv_bench.cu)
    target_include_directories(glm_mv_bench PRIVATE ${_maya_gpu_include_directories})
    target_link_libraries(glm_mv_bench PRIVATE maya_kernels ${_maya_gpu_runtime_target})
    add_executable(glm_pack_graph_test tests/glm_pack_graph_test.cpp)
    target_include_directories(glm_pack_graph_test PRIVATE ${_maya_gpu_include_directories})
    target_link_libraries(glm_pack_graph_test PRIVATE maya_engine ${_maya_gpu_runtime_target})
    # Full-pack diagnostic: compare batched prefill with the token-at-a-time reference on one GPU.
    add_executable(glm_prefill_probe tests/glm_prefill_probe.cpp)
    target_include_directories(glm_prefill_probe PRIVATE ${_maya_gpu_include_directories})
    target_link_libraries(glm_prefill_probe PRIVATE maya_engine ${_maya_gpu_runtime_target})
  endif()
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/core/file_expert_source_test.cpp")
    enable_testing()
    add_executable(file_expert_source_test tests/core/file_expert_source_test.cpp)
    target_link_libraries(file_expert_source_test PRIVATE maya_engine)
    add_test(NAME file_expert_source_test COMMAND file_expert_source_test)
    set_tests_properties(file_expert_source_test PROPERTIES TIMEOUT 60)
  endif()
  # the expert cache's tail lent to the on-demand vision encoder and taken back (needs a GPU: 77 skips)
  if(MAYA_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/core/expert_cache_lend_test.cpp")
    enable_testing()
    add_executable(expert_cache_lend_test tests/core/expert_cache_lend_test.cpp)
    target_include_directories(expert_cache_lend_test PRIVATE ${_maya_gpu_include_directories})
    target_link_libraries(expert_cache_lend_test PRIVATE maya_engine ${_maya_gpu_runtime_target})
    add_test(NAME expert_cache_lend_test COMMAND expert_cache_lend_test)
    # RUN_SERIAL: it checks the card's free VRAM (cudaMemGetInfo) before and after each lend, which any other test on
    # the GPU moves - under ctest -j4 "the free VRAM is back where it was" failed on another test's allocations
    set_tests_properties(expert_cache_lend_test PROPERTIES TIMEOUT 60 SKIP_RETURN_CODE 77 RUN_SERIAL TRUE)
  endif()
  # --expert-profile-save's profile (rank_learned_profile, write_expert_profile) and the profile header's version
  # (a version other than 1 is refused by its number); the split decode's groups (split_groups); the EXL3 prompt
  # experts' tensor-core switch by chunk length (exl3_mma_rows): CPU only
  # (a version other than 1 is refused by its number); the split decode's groups (split_groups); where a read cuts to
  # keep its system prompt's state (prefix_cut): CPU only
  # (a version other than 1 is refused by its number); the split decode's groups (split_groups): CPU only
  # (a version other than 1 is refused by its number); the split decode's groups (split_groups); the pieces a prompt is
  # read in between decode steps (prefill_pieces): CPU only
  foreach(_t expert_profile_save_test expert_profile_version_test split_groups_test exl3_mma_rows_test prefix_cut_test mtp_rows_test prefill_pieces_test)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/core/${_t}.cpp")
      enable_testing()
      add_executable(${_t} tests/core/${_t}.cpp)
      # (maya_prefill after maya_engine, as the engines link: on HIP glm_prefill.cu uses its Gemm - #355)
      target_link_libraries(${_t} PRIVATE maya_engine maya_prefill)
      add_test(NAME ${_t} COMMAND ${_t})
      set_tests_properties(${_t} PROPERTIES TIMEOUT 60)
    endif()
  endforeach()

  # `speedy generate` (P2.S6).  The FIRST user-facing program: everything under it is a component, and this is
  # what composes them into a token.  No tokenizer - the prompt arrives as ids - because Gate C1 compares logits
  # against llama.cpp on the SAME ids and a tokenizer on one side of that comparison is a second variable.
  # plan v0.3 P5: batched prompt processing (tensor-core GEMMs through cuBLAS).
  add_library(maya_prefill STATIC src/prefill/gemm.cu src/prefill/kernels.cu src/prefill/prefill.cpp)
  target_include_directories(maya_prefill PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include ${_maya_gpu_include_directories})
  target_link_libraries(maya_prefill PUBLIC maya_engine ${_maya_gpu_blas_target} ${_maya_gpu_runtime_target})
  if(MAYA_ENABLE_HIP AND MAYA_HIPBLASLT_AVAILABLE)
    target_compile_definitions(maya_prefill PRIVATE MAYA_HIPBLASLT_AVAILABLE=1)
    target_link_libraries(maya_prefill PRIVATE roc::hipblaslt)

    add_executable(tune_hipblaslt tools/hip/tune_hipblaslt.cpp)
    target_link_libraries(tune_hipblaslt PRIVATE hip::host roc::hipblas roc::hipblaslt)
  endif()

  add_executable(speedy-glm53 src/program/generate.cpp)
  target_include_directories(speedy-glm53 PRIVATE ${_maya_gpu_include_directories})
  target_link_libraries(speedy-glm53 PRIVATE maya_engine maya_prefill maya_spec ${_maya_gpu_runtime_target})


  # Tells tests/CMakeLists.txt to add the CUDA-dependent Catch2 target.  It cannot be declared there
  # unconditionally: tests/ is added at the end of this file, but the flag has to be known before it runs.
  if(MAYA_ENABLE_CUDA)
    set(MAYA_CUDA_TESTS ON)
  endif()
endif()

# ---- maya_kernels_cpu (P2.S3) ----
#
# A SEPARATE LIBRARY from `maya_kernels`, and `/arch:AVX512` is set on the SOURCE rather than on the target
# so that the flag applies only to the TU that needs it.  Both parts matter:
#
#   * the CPU expert kernel uses `_mm256_dpbusd_epi32` (AVX512-VNNI) and `_mm256_multishift_epi64_epi8`
#     (AVX512-VBMI); without the flag MSVC reports undeclared intrinsics and never mentions AVX-512;
#   * a TU compiled WITH `/arch:AVX512` may use AVX-512 in ANY of its code, so the scalar fallback and the
#     test drivers must NOT be in it - otherwise the fallback is not a fallback, it is the same bet with
#     worse opt-out.  `cpu_require_expert_support()` therefore refuses at startup on a CPU without the
#     features, and the fallback exists for tests, exactly as P2.S3 specifies.
# Plan v0.3 P6: speculation components that need no GPU.
add_library(maya_spec STATIC src/spec/suffix_drafter.cpp src/spec/controller.cpp src/spec/draft_policy.cpp)
target_include_directories(maya_spec PUBLIC include)
if(MAYA_BUILD_TESTS)
  add_executable(suffix_drafter_test src/spec/suffix_drafter_test.cpp)
  target_link_libraries(suffix_drafter_test PRIVATE maya_spec)
  add_test(NAME suffix_drafter_test COMMAND suffix_drafter_test)
  add_executable(controller_test src/spec/controller_test.cpp)
  target_link_libraries(controller_test PRIVATE maya_spec)
  add_test(NAME controller_test COMMAND controller_test)
  add_executable(draft_policy_test src/spec/draft_policy_test.cpp)
  target_link_libraries(draft_policy_test PRIVATE maya_spec)
  add_test(NAME draft_policy_test COMMAND draft_policy_test)
  # the cost-aware window (maya-ds4's DS4_DRAFT_COST=1): synthetic round times and acceptance, the lookup unchanged
  add_executable(draft_cost_test src/spec/draft_cost_test.cpp)
  target_link_libraries(draft_cost_test PRIVATE maya_spec)
  add_test(NAME draft_cost_test COMMAND draft_cost_test)
  # the serve loop's conversation-cache retention policy (header-only, no library to link)
  add_executable(conv_cache_test src/program/conv_cache_test.cpp)
  target_include_directories(conv_cache_test PRIVATE include)
  add_test(NAME conv_cache_test COMMAND conv_cache_test)
  # the allocation failures the recovery recognizes: a prompt-path failure ends the request, not the process
  # (header-only, no library to link)
  add_executable(prefill_failure_test src/prefill/failure_test.cpp)
  target_include_directories(prefill_failure_test PRIVATE include)
  add_test(NAME prefill_failure_test COMMAND prefill_failure_test)
endif()

set(_maya_cpu_sources src/kernels/cpu/pool.cpp src/kernels/cpu/expert_layout.cpp
                        src/kernels/cpu/exl3_ref.cpp)
if(MAYA_CPU_X86)
  list(APPEND _maya_cpu_sources src/kernels/cpu/expert.cpp src/kernels/cpu/q2_avx2.cpp
       src/kernels/cpu/exl3_cpu.cpp)
else()
  list(APPEND _maya_cpu_sources src/kernels/cpu/portable.cpp)
endif()
add_library(maya_kernels_cpu STATIC ${_maya_cpu_sources})
target_include_directories(maya_kernels_cpu PUBLIC include)
# Plan v0.3 P6: only the kernel files get the AVX-512 / AVX2 flags; the pool and the probe run on any x86-64,
# and the engine picks the kernels at run time (cpu_avx512_ok).
if(MAYA_CPU_X86 AND MSVC)
  set_source_files_properties(src/kernels/cpu/expert.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
  set_source_files_properties(src/kernels/cpu/q2_avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
elseif(MAYA_CPU_X86)
  # GCC/Clang spell it differently, and `-mavx512vnni` alone is not enough: VBMI is a separate feature bit.
  # A toolchain whose assembler has no VNNI (#535: Rocky Linux 9's GCC 11 + binutils 2.35, "unsupported instruction
  # `vpdpbusd'") builds the kernel with AVX512-BW's u8 x s8 dot products instead - the same sums (expert.cpp) - and
  # MAYA_CPU_VNNI_EMULATE=ON chooses that on any toolchain (tests)
  option(MAYA_CPU_VNNI_EMULATE "CPU expert kernel: AVX512-BW in place of VNNI's dot products" OFF)
  include(CheckCXXSourceCompiles)
  # ... and the GGUF experts' CPU rows (src/ds4/ds4_gguf_cpu.cpp) have an AVX-VNNI tier (VEX-encoded vpdpbusd), which
  # the same assemblers refuse: without it that tier is left out (MAYA_NO_AVXVNNI) and the AVX2 one runs in its place;
  # the same for the IQ2 / IQ3 rows' AVX-VNNI form (src/kernels/cpu/iq2v_rows.cpp, iq3v_rows.cpp: VEX vpdpwssd)
  set(CMAKE_REQUIRED_FLAGS "-mavx2 -mavxvnni")
  check_cxx_source_compiles([=[
#include <immintrin.h>
__m256i f(__m256i a, __m256i b, __m256i c) { return _mm256_dpbusd_avx_epi32(a, b, c); }
int main() { return 0; }
]=] MAYA_TOOLCHAIN_AVXVNNI)
  unset(CMAKE_REQUIRED_FLAGS)
  if(NOT MAYA_TOOLCHAIN_AVXVNNI)
    message(STATUS "Maya: the assembler has no AVX-VNNI - the GGUF experts' CPU rows are built without that tier")
    add_compile_definitions(MAYA_NO_AVXVNNI)
  endif()
  set(CMAKE_REQUIRED_FLAGS "-mavx512f -mavx512bw -mavx512vl -mavx512dq -mavx512vnni -mavx512vbmi -mf16c -mfma")
  check_cxx_source_compiles([=[
#include <immintrin.h>
__m256i f(__m256i a, __m256i b, __m256i c) { return _mm256_dpbusd_epi32(a, b, c); }
__m512i g(__m512i a, __m512i b, __m512i c) { return _mm512_dpbusd_epi32(a, b, c); }
int main() { return 0; }
]=] MAYA_CPU_VNNI_ASM)
  unset(CMAKE_REQUIRED_FLAGS)
  if(MAYA_CPU_VNNI_ASM AND NOT MAYA_CPU_VNNI_EMULATE)
    set_source_files_properties(src/kernels/cpu/expert.cpp
                                PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx512vnni;-mavx512vbmi;-mf16c;-mfma")
  else()
    if(NOT MAYA_CPU_VNNI_EMULATE)
      message(STATUS "Maya: the compiler or its assembler has no AVX512-VNNI - the CPU expert kernel uses AVX512-BW's "
                     "dot products (the same sums)")
    endif()
    set_source_files_properties(src/kernels/cpu/expert.cpp
                                PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx512vbmi;-mf16c;-mfma"
                                           COMPILE_DEFINITIONS "MAYA_CPU_DPBUSD_BW=1")
  endif()
  set_source_files_properties(src/kernels/cpu/q2_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c")
endif()
find_package(Threads REQUIRED)
target_link_libraries(maya_kernels_cpu PUBLIC Threads::Threads)

# ---- plan v0.3 P6: the i-quant models' CPU experts (IQ2_XS / IQ3_XXS files) ----
#
# The CPU computes a native expert with ggml-cpu's own dot products (`ggml_get_type_traits_cpu`), so an IQ
# weight means exactly what it means in llama.cpp.  ggml is built static from a llama.cpp checkout: a local one
# with -DMAYA_GGML_DIR=..., otherwise the pinned upstream commit (third_party/ggml/VERSION.txt).
option(MAYA_NATIVE_EXPERTS "Native (IQ) expert support through ggml-cpu" ON)
set(MAYA_GGML_DIR "" CACHE PATH "llama.cpp checkout to take ggml from (empty: fetch the pinned commit)")
if(MAYA_PREFILL_MMQ AND NOT MAYA_NATIVE_EXPERTS)
  message(FATAL_ERROR "MAYA_PREFILL_MMQ requires MAYA_NATIVE_EXPERTS=ON for GGML sources")
endif()
if(MAYA_NATIVE_EXPERTS)
  enable_language(C)
  set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
  set(GGML_STATIC ON CACHE BOOL "" FORCE)
  set(GGML_CUDA OFF CACHE BOOL "" FORCE)
  set(GGML_OPENMP OFF CACHE BOOL "" FORCE)
  set(GGML_BACKEND_DL OFF CACHE BOOL "" FORCE)
  set(GGML_BUILD_TESTS OFF CACHE BOOL "" FORCE)
  set(GGML_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
  if(MAYA_CPU_ARM64)
    set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
    if(NOT GGML_CPU_ARM_ARCH)
      set(GGML_CPU_ARM_ARCH "armv8.6-a+dotprod+i8mm+fp16" CACHE STRING "ggml-cpu ARM arch flags" FORCE)
    endif()
  elseif(MAYA_PORTABLE)
    set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
    foreach(_f GGML_AVX GGML_AVX2 GGML_FMA GGML_F16C GGML_BMI2)
      set(${_f} ON CACHE BOOL "" FORCE)
    endforeach()
  else()
    set(GGML_NATIVE ON CACHE BOOL "" FORCE)
    if(MSVC AND MAYA_CPU_X86)
      # ggml-cpu's AVX2/FMA choice from the CPU itself, not from test programs Smart App Control can block
      include(cmake/win_cpu_guard.cmake)
      maya_win_cpu_guard_seed()
    endif()
  endif()
  if(MAYA_GGML_DIR)
    add_subdirectory(${MAYA_GGML_DIR}/ggml ${CMAKE_BINARY_DIR}/ggml EXCLUDE_FROM_ALL)
  else()
    include(FetchContent)
    FetchContent_Declare(speedy_llamacpp
      GIT_REPOSITORY https://github.com/ggml-org/llama.cpp.git
      GIT_TAG 3cf03257f219afbe7334045ff7c6a06ac68c627d
      GIT_SHALLOW FALSE)
    FetchContent_GetProperties(speedy_llamacpp)
    if(NOT speedy_llamacpp_POPULATED)
      FetchContent_Populate(speedy_llamacpp)
    endif()
    add_subdirectory(${speedy_llamacpp_SOURCE_DIR}/ggml ${CMAKE_BINARY_DIR}/ggml EXCLUDE_FROM_ALL)
  endif()
  if(COMMAND maya_win_cpu_guard_check)
    maya_win_cpu_guard_check()
  endif()
  if(MAYA_CPU_PPC64 AND TARGET ggml-cpu)
    # ggml-cpu picks -mcpu from /proc/cpuinfo when GGML_NATIVE is on (a POWER9 host gets -mcpu=power9, which enables
    # the VSX paths its quants.c guards with __POWER9_VECTOR__); its `vector` keyword needs the GNU extensions the
    # file-scope CMAKE_CXX_EXTENSIONS OFF would otherwise take away
    set_target_properties(ggml-cpu PROPERTIES CXX_EXTENSIONS ON)
  endif()
  # part of maya_kernels_cpu (the pool calls these and they call its CPU probe: one library, so GNU ld's
  # one-pass static linking has no cycle to resolve)
  if(MAYA_CPU_X86)
    target_sources(maya_kernels_cpu PRIVATE src/kernels/cpu/native_expert.cpp src/kernels/cpu/iq_avx512.cpp
                                             src/kernels/cpu/iq_avx2.cpp src/kernels/cpu/kq_avx512.cpp
                                             src/kernels/cpu/iq_avx512_one.cpp src/kernels/cpu/iq2v_rows.cpp
                                             src/kernels/cpu/iq3v_rows.cpp)
  else()
    target_sources(maya_kernels_cpu PRIVATE src/kernels/cpu/native_expert.cpp)
  endif()
  target_include_directories(maya_kernels_cpu PRIVATE third_party/ggml)
  if(MAYA_CPU_X86 AND MSVC)
    set_source_files_properties(src/kernels/cpu/iq_avx512.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
    set_source_files_properties(src/kernels/cpu/kq_avx512.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
    # Match the non-MSVC no-contraction mode: IQ1_M's subnormal-scale parity checks need it too.
    set_source_files_properties(src/kernels/cpu/iq_avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2;/fp:strict")
    set_source_files_properties(src/kernels/cpu/iq_avx512_one.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
    # (the second-generation IQ2 rows: VEX encodings throughout - without /arch the compiler's own SSE code beside
    #  them cost a third of their speed on Golden Cove.  Their AVX-512 forms are compiled on their own under
    #  /arch:AVX512 (the *_z.cpp files, MAYA_IQV_SPLIT): under /arch:AVX2 they ran at about half their speed, so the
    #  CPU's pick took AVX2 forms that lose once every thread runs - Windows decode -40% on a 48-thread Xeon, #1235.
    #  The caller runs each form only where the CPU takes it)
    target_sources(maya_kernels_cpu PRIVATE src/kernels/cpu/iq2v_rows_z.cpp src/kernels/cpu/iq3v_rows_z.cpp)
    set_source_files_properties(src/kernels/cpu/iq2v_rows.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2;/fp:strict"
                                COMPILE_DEFINITIONS "MAYA_IQV_SPLIT=1")
    set_source_files_properties(src/kernels/cpu/iq2v_rows_z.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512;/fp:strict")
    # (the second-generation IQ3_XXS / IQ4_XS / 4-bit IQ2_XXS rows: the same, for the same reason)
    set_source_files_properties(src/kernels/cpu/iq3v_rows.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2;/fp:strict"
                                COMPILE_DEFINITIONS "MAYA_IQV_SPLIT=1")
    set_source_files_properties(src/kernels/cpu/iq3v_rows_z.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512;/fp:strict")
  elseif(MAYA_CPU_X86)
    # (the second-generation IQ2 rows: each function's instruction set its own, no contraction)
    set_source_files_properties(src/kernels/cpu/iq2v_rows.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
    set_source_files_properties(src/kernels/cpu/iq3v_rows.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
    # (no VNNI / VBMI needed - cpu_avx512bw_ok() is enough to run them; no FP contraction: their sums must take
    # ggml-cpu's float steps exactly, see iq_avx512.cpp)
    set_source_files_properties(src/kernels/cpu/iq_avx512.cpp PROPERTIES COMPILE_OPTIONS
                                "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mf16c;-mfma;-ffp-contract=off")
    set_source_files_properties(src/kernels/cpu/iq_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c;-ffp-contract=off")
    # the one-token IQ2_XXS rows: VBMI's multishift and BMI2's pdep (run only where cpu_avx512_ok() and BMI2 say so)
    set_source_files_properties(src/kernels/cpu/iq_avx512_one.cpp PROPERTIES COMPILE_OPTIONS
                                "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx512vbmi;-mbmi2;-mf16c;-mfma;-ffp-contract=off")
    # (AVX-512F/BW only: Skylake-SP Xeons have no VNNI, and this kernel does not need it)
    set_source_files_properties(src/kernels/cpu/kq_avx512.cpp PROPERTIES COMPILE_OPTIONS
                                "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mf16c;-mfma")
  endif()
  target_link_libraries(maya_kernels_cpu PUBLIC ggml-cpu ggml-base)
  target_compile_definitions(maya_kernels_cpu PUBLIC MAYA_NATIVE_EXPERTS=1)
  if(MAYA_BUILD_TESTS)
    add_test(NAME ds4_markov_q8_test COMMAND ds4_markov_q8_test)
    # GLM's split-base expert rows (the CPU lane on a GGUF's own gate/up/down tensors) vs the contiguous blob path
    add_executable(native_split_test src/kernels/cpu/native_split_test.cpp)
    target_link_libraries(native_split_test PRIVATE maya_kernels_cpu)
    add_test(NAME native_split_test COMMAND native_split_test)
    # a native layer whose gate and up are of two types (Qwen3.8 UD-IQ1_S blk.18): layout, rows vs ggml-cpu, pack index
    add_executable(native_mixed_test src/kernels/cpu/native_mixed_test.cpp)
    target_link_libraries(native_mixed_test PRIVATE maya_kernels_cpu)
    add_test(NAME native_mixed_test COMMAND native_mixed_test)
    # the multi-token expert rows (iq_avx512 / iq_avx2) bit for bit against ggml-cpu's dot, and GLM's split rows for a
    # window of tokens against the same tokens one at a time
    if(MAYA_CPU_X86)   # (#471: x86-only kernels - native rows, the IQ1_S rows without pdep)
      add_executable(native_rows_exact_test src/kernels/cpu/native_rows_exact_test.cpp)
      target_link_libraries(native_rows_exact_test PRIVATE maya_kernels_cpu)
      add_test(NAME native_rows_exact_test COMMAND native_rows_exact_test)
      # DeepSeek's CPU-lane IQ1_S rows (src/ds4/ds4_iq_cpu.cpp) bit for bit against ggml-cpu's dot: the form without pdep
      # (AMD Zen / Zen+ / Zen 2's default) forced on any CPU, and the measured choice
      add_executable(ds4_iq1_rows_test tests/ds4_iq1_rows_test.cpp src/ds4/ds4_iq_cpu.cpp)
      target_include_directories(ds4_iq1_rows_test PRIVATE third_party/ggml)
      target_link_libraries(ds4_iq1_rows_test PRIVATE maya_kernels_cpu)
      add_test(NAME ds4_iq1_rows_nopdep COMMAND ds4_iq1_rows_test)
      set_tests_properties(ds4_iq1_rows_nopdep PROPERTIES ENVIRONMENT DS4_IQ1_PDEP=0)
      add_test(NAME ds4_iq1_rows_measured COMMAND ds4_iq1_rows_test)
      set_tests_properties(ds4_iq1_rows_measured PROPERTIES ENVIRONMENT DS4_IQ1_PDEP=1)
      # maya-ling's CPU lane (the post-SiLU clamp: iq_cpu_gate_up / iq_cpu_q4x_gate_up with a negative limit, built with
      # MAYA_LING_SWIGLU as maya-ling builds that file) against ggml-cpu's dot, bit for bit.  No GPU.
      add_executable(ling_gu_clamp_test tests/ling_gu_clamp_test.cpp src/ds4/ds4_iq_cpu.cpp)
      target_include_directories(ling_gu_clamp_test PRIVATE third_party/ggml)
      target_compile_definitions(ling_gu_clamp_test PRIVATE MAYA_LING_SWIGLU)
      target_link_libraries(ling_gu_clamp_test PRIVATE maya_kernels_cpu)
      add_test(NAME ling_gu_clamp_test COMMAND ling_gu_clamp_test)
      # the same rows' time an expert, 1 / 2 / 4 tokens, one thread and a pool (a bench, not a test: it includes the
      # source to reach the row forms)
      add_executable(ds4_iq1_bench tests/ds4_iq1_bench.cpp)
      target_include_directories(ds4_iq1_bench PRIVATE third_party/ggml)
      target_link_libraries(ds4_iq1_bench PRIVATE maya_kernels_cpu)
    endif()
  endif()
  if(MAYA_BUILD_TESTS AND (MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP))
    # the dense GEMV for several conversations at once (mv_nt) against the one-conversation GEMV, bit for bit; the
    # second run with the generic kernel alone (synthetic weights from ggml's quantizers)
    add_executable(glm_mv_nt_test tests/glm_mv_nt_test.cu)
    target_include_directories(glm_mv_nt_test PRIVATE ${_maya_gpu_include_directories})
    target_link_libraries(glm_mv_nt_test PRIVATE maya_kernels ggml-base ${_maya_gpu_runtime_target})
    add_test(NAME glm_mv_nt_test COMMAND glm_mv_nt_test)
    add_test(NAME glm_mv_nt_generic COMMAND glm_mv_nt_test)
    set_tests_properties(glm_mv_nt_generic PROPERTIES ENVIRONMENT MAYA_GLM_MV_GENERIC=1)
    set_tests_properties(glm_mv_nt_test glm_mv_nt_generic PROPERTIES TIMEOUT 300)
  endif()
  if(MAYA_ENABLE_CUDA)
    # prompt-speed plan step 2b: llama.cpp's MMQ kernels (ggml-cuda, MIT) for the prompt path's experts, compiled
    # from the same checkout as ggml above - only mmq.cuh's instances for the packs' types and the quantizer, with
    # the few host symbols of ggml-cuda.cu they use in src/prefill/ggml_cuda_host.cu
    if(MAYA_GGML_DIR)
      set(_maya_gg ${MAYA_GGML_DIR}/ggml)
    else()
      set(_maya_gg ${speedy_llamacpp_SOURCE_DIR}/ggml)
    endif()
    # The build-tree copy of ggml-cuda gets third_party/ggml/mmq-fused-swiglu.patch: fused expert SwiGLU and
    # explicit IQ1_S/IQ2_S/IQ3_S register-byte extraction. NVCC 13.2 on Windows can miscompile local byte-pointer
    # aliases into out-of-bounds codebook reads (covered by the independent CPU-dot regression).
    # Padded destination IDs in partial expert tiles are also guarded before loading shared memory.
    # The checkout stays untouched. The copy is redone when the checkout, its mmq.cuh or the patch changes. A checkout the patch
    # does not apply to builds from its own sources, and the prompt path keeps the separate SwiGLU kernel.
    set(_maya_mmq_patch ${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml/mmq-fused-swiglu.patch)
    set(_maya_mmq_copy ${CMAKE_BINARY_DIR}/speedy-ggml-cuda)
    file(SHA256 ${_maya_mmq_patch} _maya_mmq_patch_sha)
    file(SHA256 ${_maya_gg}/src/ggml-cuda/mmq.cuh _maya_mmq_src_sha)
    set(_maya_mmq_stamp "${_maya_gg}|${_maya_mmq_src_sha}|${_maya_mmq_patch_sha}")
    set(_maya_mmq_done "")
    if(EXISTS ${_maya_mmq_copy}/.speedy-stamp)
      file(READ ${_maya_mmq_copy}/.speedy-stamp _maya_mmq_done)
    endif()
    set(_maya_mmq_glu ON)
    if(NOT _maya_mmq_done STREQUAL _maya_mmq_stamp)
      find_package(Git)
    endif()
    if(NOT _maya_mmq_done STREQUAL _maya_mmq_stamp AND NOT GIT_FOUND)
      # (a source zip without git - docs/WINDOWS.md offers one: the checkout's own MMQ sources, as for a patch that
      # does not apply)
      message(WARNING "git was not found to apply third_party/ggml/mmq-fused-swiglu.patch: the pinned MMQ sources are "
                      "built as they are, and the prompt path keeps the separate SwiGLU kernel")
      set(_maya_mmq_glu OFF)
    elseif(NOT _maya_mmq_done STREQUAL _maya_mmq_stamp)
      file(REMOVE_RECURSE ${_maya_mmq_copy})
      file(COPY ${_maya_gg}/src/ggml-cuda/ DESTINATION ${_maya_mmq_copy})
      # (GIT_CEILING_DIRECTORIES: git applies the patch as a plain patch tool, not inside the repository holding the
      # build tree)
      execute_process(COMMAND ${CMAKE_COMMAND} -E env GIT_CEILING_DIRECTORIES=${CMAKE_BINARY_DIR}
                              ${GIT_EXECUTABLE} apply --ignore-whitespace ${_maya_mmq_patch}
                      WORKING_DIRECTORY ${_maya_mmq_copy} RESULT_VARIABLE _maya_mmq_rc ERROR_VARIABLE _maya_mmq_err)
      if(_maya_mmq_rc EQUAL 0)
        file(WRITE ${_maya_mmq_copy}/.speedy-stamp "${_maya_mmq_stamp}")
      else()
        message(WARNING "third_party/ggml/mmq-fused-swiglu.patch (made for the pinned ggml, third_party/ggml/VERSION.txt) "
                        "does not apply to ${_maya_gg}/src/ggml-cuda - its own MMQ sources are built and "
                        "the prompt path keeps the separate SwiGLU kernel:\n${_maya_mmq_err}")
        file(REMOVE_RECURSE ${_maya_mmq_copy})
        set(_maya_mmq_glu OFF)
      endif()
    endif()
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${_maya_mmq_patch} ${_maya_gg}/src/ggml-cuda/mmq.cuh)
    if(_maya_mmq_glu)
      set(_maya_mmq ${_maya_mmq_copy})
    else()
      set(_maya_mmq ${_maya_gg}/src/ggml-cuda)
    endif()
    add_library(maya_mmq STATIC src/prefill/moe_mmq.cu src/prefill/ggml_cuda_host.cu ${_maya_mmq}/quantize.cu
                ${_maya_mmq}/convert.cu)
    if(_maya_mmq_glu)
      target_compile_definitions(maya_mmq PRIVATE MAYA_MMQ_GLU=1)
    endif()
    foreach(_t q2_0 iq2_xxs iq2_xs iq2_s iq3_xxs iq3_s iq4_nl iq4_xs q8_0 iq1_s q2_k q3_k q4_k q5_k q6_k q5_0)   # q8_0: the drafter's matrices (E-9); iq1_s, k-quants: GLM experts
      target_sources(maya_mmq PRIVATE ${_maya_mmq}/template-instances/mmq-instance-${_t}.cu)
    endforeach()
    target_include_directories(maya_mmq PRIVATE ${_maya_gg}/include ${_maya_gg}/src ${_maya_mmq}
                               PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_compile_options(maya_mmq PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda -use_fast_math>)
    if(MSVC)
      target_compile_options(maya_mmq PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/bigobj>)
      target_compile_options(maya_mmq PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8>)
    endif()
    target_link_libraries(maya_mmq PUBLIC ggml-base ${_maya_gpu_runtime_target})
    target_link_libraries(maya_prefill PUBLIC maya_mmq)
    target_compile_definitions(maya_prefill PUBLIC MAYA_PREFILL_MMQ=1)
    # the GLM fast path's prompt path (src/core/glm_prefill.cu) multiplies its experts with MMQ too
    target_link_libraries(maya_engine PUBLIC maya_mmq ${_maya_gpu_blas_target})
    if(MAYA_BUILD_TESTS)
      # the fused gate/up + SwiGLU product against the plain product + the SwiGLU kernel, bit for bit (synthetic
      # weights from ggml's quantizers)
      add_executable(glm_mmq_glu_test tests/glm_mmq_glu_test.cu)
      target_include_directories(glm_mmq_glu_test PRIVATE ${_maya_gpu_include_directories})
      target_link_libraries(glm_mmq_glu_test PRIVATE maya_mmq maya_kernels ggml-base ${_maya_gpu_runtime_target})
      add_test(NAME glm_mmq_glu_test COMMAND glm_mmq_glu_test)
      set_tests_properties(glm_mmq_glu_test PROPERTIES TIMEOUT 300)
    endif()
  elseif(MAYA_PREFILL_MMQ)
    # Compile only the pinned GGML MMQ and activation-quantizer sources used by prefill. This uses
    # common.cuh's native HIP path without enabling a second GGML HIP backend.
    if(MAYA_GGML_DIR)
      set(_maya_gg "${MAYA_GGML_DIR}/ggml")
    else()
      set(_maya_gg "${speedy_llamacpp_SOURCE_DIR}/ggml")
    endif()
    set(_maya_mmq "${_maya_gg}/src/ggml-cuda")
    if(NOT EXISTS "${_maya_mmq}/common.cuh" OR NOT EXISTS "${_maya_mmq}/quantize.cu")
      message(FATAL_ERROR "The selected GGML source is missing the ggml-cuda MMQ sources: ${_maya_mmq}")
    endif()
    set(_maya_mmq_sources
      src/prefill/moe_mmq.cu
      src/prefill/moe_fused_rdna4.cu
      src/prefill/ggml_cuda_host.cu
      "${_maya_mmq}/quantize.cu"
      "${_maya_mmq}/convert.cu")
    target_compile_definitions(maya_engine PRIVATE MAYA_HIP_PREFILL_FUSED=1)
    foreach(_t q2_0 iq2_xxs iq2_xs iq2_s iq3_xxs iq3_s iq4_nl iq4_xs q8_0 iq1_s q2_k q3_k q4_k q5_k q6_k q5_0)
      list(APPEND _maya_mmq_sources "${_maya_mmq}/template-instances/mmq-instance-${_t}.cu")
    endforeach()
    set_source_files_properties(${_maya_mmq_sources} PROPERTIES LANGUAGE HIP)
    add_library(maya_mmq STATIC ${_maya_mmq_sources})
    target_include_directories(maya_mmq
      PRIVATE "${_maya_gg}/include" "${_maya_gg}/src" "${_maya_mmq}"
      PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_compile_definitions(maya_mmq PRIVATE GGML_USE_HIP=1)
    target_link_libraries(maya_mmq PUBLIC ggml-base hip::host roc::hipblas)
    target_link_libraries(maya_prefill PUBLIC maya_mmq)
    target_compile_definitions(maya_prefill PUBLIC MAYA_PREFILL_MMQ=1)

    # Maya's GLM batched prompt path calls MMQ and BLAS directly, as on CUDA.
    target_link_libraries(maya_engine PUBLIC maya_mmq ${_maya_gpu_blas_target})
    # Numerical diagnostic: synthetic layouts by default, optional first-expert IQ3_XXS/IQ4_NL check with a pack.
    add_executable(hip_prefill_mmq_parity tests/hip/prefill_mmq_parity.cpp)
    target_include_directories(hip_prefill_mmq_parity PRIVATE "${_maya_gg}/include")
    target_link_libraries(hip_prefill_mmq_parity PRIVATE maya_prefill)
    add_test(NAME hip_prefill_mmq_parity COMMAND hip_prefill_mmq_parity)
    set_tests_properties(hip_prefill_mmq_parity PROPERTIES TIMEOUT 120)
    list(APPEND _maya_hip_tests hip_prefill_mmq_parity)
    add_executable(hip_prefill_fused_parity tests/hip/prefill_fused_parity.cpp)
    target_include_directories(hip_prefill_fused_parity PRIVATE "${_maya_gg}/include")
    target_link_libraries(hip_prefill_fused_parity PRIVATE maya_prefill maya_kernels)
    add_test(NAME hip_prefill_fused_parity COMMAND hip_prefill_fused_parity)
    set_tests_properties(hip_prefill_fused_parity PROPERTIES TIMEOUT 180 SKIP_RETURN_CODE 77)
    list(APPEND _maya_hip_tests hip_prefill_fused_parity)
    # the fused experts' speed at a layer's shape (not a test: hip_prefill_fused_bench [tokens] [reps] [gu] [down] [ds4])
    add_executable(hip_prefill_fused_bench EXCLUDE_FROM_ALL tests/hip/prefill_fused_bench.cpp)
    target_include_directories(hip_prefill_fused_bench PRIVATE "${_maya_gg}/include")
    target_link_libraries(hip_prefill_fused_bench PRIVATE maya_prefill maya_kernels)
  endif()
  if(MAYA_ENABLE_HIP)
    # Optional real-model diagnostic: pass the GGUF shard containing the native PLE key.
    add_executable(hip_ple_iq4 tests/hip/ple_iq4.cpp)
    target_link_libraries(hip_ple_iq4 PRIVATE maya_kernels maya_hip_runtime ggml-base)
  endif()
  if(MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP)
    add_executable(native_expert_parity src/kernels/native_expert_parity.cpp)
    target_include_directories(native_expert_parity PRIVATE ${_maya_gpu_include_directories})
    target_link_libraries(native_expert_parity PRIVATE maya_kernels maya_kernels_cpu maya_artifact ${_maya_gpu_runtime_target})
  endif()
endif()

if(MAYA_ENABLE_CUDA AND MAYA_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/bench/micro/hit_cpu_order_parity.cu")
  add_executable(hit_cpu_order_parity bench/micro/hit_cpu_order_parity.cu)
  target_link_libraries(hit_cpu_order_parity PRIVATE maya_kernels maya_kernels_cpu ${_maya_gpu_runtime_target})
endif()

if(MAYA_BUILD_TESTS)
  # Plan v0.3 P6: one expert applied to several tokens, bitwise vs the single-token kernel (synthetic, CPU only).
  # plan v0.3 P5: the device dequantizers vs the artifact's CPU dequantizers on the real shards (not a ctest: needs
  # the 38 GB model; run it by hand or from tools/gpu_session.py)
  if(MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP)   # #93: it needs the device dequantizers and a GPU runtime
    add_executable(dequant_bf16_test src/kernels/dequant_bf16_test.cpp)
    target_link_libraries(dequant_bf16_test PRIVATE maya_kernels maya_artifact ${_maya_gpu_runtime_target})
  endif()

  add_executable(expert_multi_test src/kernels/cpu/expert_multi_test.cpp)
  target_link_libraries(expert_multi_test PRIVATE maya_kernels_cpu)
  add_test(NAME expert_multi_test COMMAND expert_multi_test)

  add_executable(expert_parity src/kernels/cpu/expert_parity.cpp)
  target_link_libraries(expert_parity PRIVATE maya_kernels_cpu)
  # The pack is a REQUIRED input, not an optional one: this test compares against a real expert blob, and a
  # missing file must never be reported as a pass by a test that skipped everything.  Not on the PC (it is not in
  # the repo), or a CPU without the VNNI kernel's features: exit 77, a SKIP that says why; a short pack fails.
  add_test(NAME expert_parity COMMAND expert_parity --selftest
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})

  add_executable(pool_test src/kernels/cpu/pool_test.cpp)
  target_link_libraries(pool_test PRIVATE maya_kernels_cpu)
  add_test(NAME pool_test COMMAND pool_test --selftest WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  set_tests_properties(expert_parity pool_test PROPERTIES SKIP_RETURN_CODE 77)   # (the same pack, the same rule)
  # issue #29: tiny batches with sleeping workers, as on a big-VRAM card; a hang fails it
  add_executable(pool_stress src/kernels/cpu/pool_stress.cpp)
  target_link_libraries(pool_stress PRIVATE maya_kernels_cpu)
  add_test(NAME pool_stress COMMAND pool_stress 20)
  # the EXL3 CPU lane's tiers on random experts: a band's compute speed, and an expert's time on T threads from DRAM
  # in the engine's jobs (what the start-up timing compares with a copy over PCIe) - a benchmark, not a test
  if(MAYA_CPU_X86)
    add_executable(exl3_cpu_bench src/kernels/cpu/exl3_cpu_bench.cpp)
    target_link_libraries(exl3_cpu_bench PRIVATE maya_kernels_cpu)
    # exl3_cpu_set_w16 (the AVX2 tier's codebook product and byte sum in 16-bit lanes, DS4_CPU_W16) against the 32-bit
    # path and a scalar model, bit for bit: every bitrate, 1-8 and 11 activations, the bands, the split-K rows, the
    # GEMM, and all 65536 states' byte sums (synthetic weights, no GPU); the second entry keeps an AVX-512 host on AVX2
    add_executable(exl3_cpu_w16_test tests/exl3_cpu_w16_test.cpp)
    target_link_libraries(exl3_cpu_w16_test PRIVATE maya_kernels_cpu)
    enable_testing()
    add_test(NAME exl3_cpu_w16_test COMMAND exl3_cpu_w16_test)
    add_test(NAME exl3_cpu_w16_test_avx2 COMMAND exl3_cpu_w16_test)
    set_tests_properties(exl3_cpu_w16_test exl3_cpu_w16_test_avx2 PROPERTIES TIMEOUT 600)
    set_tests_properties(exl3_cpu_w16_test_avx2 PROPERTIES ENVIRONMENT "MAYA_FORCE_AVX2=1")
    # MAYA_EXL3_AVX2_SHUF (the AVX2 tier's byte-aligned trellis windows by byte shuffles) against the shifts and the
    # scalar tier, bit for bit: every bitrate, 1-8 activations, the bands, the split-K rows with column runs, the GEMM
    # (synthetic weights, no GPU). Both entries keep an AVX-512 host on AVX2; the second starts with the variable set,
    # so the kernels' own start check runs. Exit 77 (skipped) where the lane does not run the AVX2 tier
    add_executable(exl3_cpu_shuf_test tests/exl3_cpu_shuf_test.cpp)
    target_link_libraries(exl3_cpu_shuf_test PRIVATE maya_kernels_cpu)
    enable_testing()
    add_test(NAME exl3_cpu_shuf_test COMMAND exl3_cpu_shuf_test)
    add_test(NAME exl3_cpu_shuf_test_env COMMAND exl3_cpu_shuf_test --env)
    set_tests_properties(exl3_cpu_shuf_test exl3_cpu_shuf_test_env PROPERTIES TIMEOUT 600 SKIP_RETURN_CODE 77)
    set_tests_properties(exl3_cpu_shuf_test PROPERTIES ENVIRONMENT "MAYA_FORCE_AVX2=1")
    set_tests_properties(exl3_cpu_shuf_test_env PROPERTIES ENVIRONMENT "MAYA_FORCE_AVX2=1;MAYA_EXL3_AVX2_SHUF=1")
    # MAYA_EXL3_NO_VBMI2 (PR #1422 follow-up): AVX-512 VBMI2 K2=8 (4 bpw) rows_avx512_k8<N> for N=1..8 against generic
    # AVX-512 VNNI and scalar, bit for bit (synthetic weights, no GPU). Exit 77 (skipped) without VBMI2 or tier 3.
    add_executable(exl3_cpu_vbmi2_test tests/exl3_cpu_vbmi2_test.cpp)
    target_link_libraries(exl3_cpu_vbmi2_test PRIVATE maya_kernels_cpu)
    add_test(NAME exl3_cpu_vbmi2_test COMMAND exl3_cpu_vbmi2_test)
    add_test(NAME exl3_cpu_vbmi2_test_env COMMAND exl3_cpu_vbmi2_test --env)
    set_tests_properties(exl3_cpu_vbmi2_test exl3_cpu_vbmi2_test_env PROPERTIES TIMEOUT 600 SKIP_RETURN_CODE 77)
    set_tests_properties(exl3_cpu_vbmi2_test_env PROPERTIES ENVIRONMENT "MAYA_EXL3_NO_VBMI2=1")
  endif()

  if(WIN32)
    add_executable(ds4_copy_cache_windows_test tests/ds4_copy_cache_windows_test.cpp)
    target_include_directories(ds4_copy_cache_windows_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME ds4_copy_cache_windows_test COMMAND ds4_copy_cache_windows_test)
  endif()

  if(UNIX AND NOT APPLE)
    add_executable(direct_file_async_test tests/platform/direct_file_async.cpp src/platform/direct_file.cpp)
    target_include_directories(direct_file_async_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_link_libraries(direct_file_async_test PRIVATE Threads::Threads)
    add_test(NAME direct_file_async_test COMMAND direct_file_async_test)
  endif()
  # Failed expert-cache reads or member transfers must not publish a partially filled spare (host-only injection).
  add_executable(ds4_cache_swap_test tests/ds4_cache_swap_test.cpp)
  target_include_directories(ds4_cache_swap_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/ds4)
  target_link_libraries(ds4_cache_swap_test PRIVATE maya_warnings)
  add_test(NAME ds4_cache_swap_test COMMAND ds4_cache_swap_test)
  # maya-ds4's RAM expert store (--ssd-cache, src/ds4/ds4_store.hpp) over files of fake experts written in the build
  # directory (~1 MB, removed): reads, where they land, eviction, the read queue, giving RAM back, preload, the miss
  # split's order, put - host code only, no GPU
  add_executable(ds4_store_test tests/ds4_store_test.cpp)
  target_include_directories(ds4_store_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/ds4)
  if(WIN32)
    # (ds4_os.hpp's Windows half includes maya/platform/commit.hpp)
    target_include_directories(ds4_store_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  endif()
  target_link_libraries(ds4_store_test PRIVATE maya_warnings Threads::Threads)
  add_test(NAME ds4_store_test COMMAND ds4_store_test ${CMAKE_CURRENT_BINARY_DIR})
  set_tests_properties(ds4_store_test PROPERTIES TIMEOUT 120)
endif()

if(MAYA_BUILD_TESTS)
  enable_testing()
  # Model-level checks may be absent from source distributions.
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/CMakeLists.txt")
    add_subdirectory(tests)
  endif()
endif()

# the glm-dsa (GLM-5.3) sources and tests, kept in their own file
include(cmake/glm_dsa.cmake OPTIONAL)

# one-engine part (engines/one): -DSPEEDY_ONE_PART=glm53
if(MAYA_ENABLE_CUDA AND EXISTS ${CMAKE_CURRENT_LIST_DIR}/../../cmake/one_engine_part.cmake)
  include(${CMAKE_CURRENT_LIST_DIR}/../../cmake/one_engine_part.cmake)
  speedy_one_part(speedy-glm53)
endif()

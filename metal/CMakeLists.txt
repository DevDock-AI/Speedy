# metal/ - Speedy on Apple Silicon (Metal), MAC-PLAN.md.  Its own CMake project like sycl/, macOS only, never part of
# the CUDA / HIP / SYCL builds.
#
# Two parts:
#   * the kernel tree (mac-kern): the runtime face src/mtl_rt.*, the MSL kernels kernels/*.metal (compiled at run time),
#     CPU references src/ref_*.cpp and the parity / bench programs tests/*.cpp;
#   * the engine (mac-design): the shared host sources from ../src, UNCHANGED - include/metal_compat goes first on the
#     include path and gives them the CUDA runtime names on Metal, as include/speedy/hip_compat does on HIP - over
#     the Metal device runtime src/gpu/runtime.cpp (metal-cpp) and the kernel library src/engine/*.
#
#   cmake -S metal -B build-metal -G Ninja -DCMAKE_BUILD_TYPE=Release -DMETAL_CPP_DIR=... [-DSPEEDY_GGML_DIR=...]
#   ninja -C build-metal
cmake_minimum_required(VERSION 3.24)
project(speedy_metal LANGUAGES C CXX OBJCXX)

if(NOT APPLE)
  message(FATAL_ERROR "metal/ builds on macOS only")
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_OBJCXX_STANDARD 20)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_FLAGS_RELEASE "-O2")
set(CMAKE_OBJCXX_FLAGS_RELEASE "-O2")

get_filename_component(SPEEDY_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/.." ABSOLUTE)
set(GGML_COMMON "${SPEEDY_ROOT}/third_party/ggml/ggml-common.h")

# ---- the kernel tree (mac-kern) ------------------------------------------------------------------------------------
# the shape the kernels and the host are compiled for: Speedy's SPEEDY_SHAPE (include/speedy/core/geometry.hpp), as in ../CMakeLists.txt
set(SPEEDY_SHAPE "flash_next" CACHE STRING "Model shape: flash_next or qwen4_35b")
if(SPEEDY_SHAPE STREQUAL "qwen4_35b")
  add_compile_definitions(SPEEDY_SHAPE_QWEN4_35B=1)
elseif(NOT SPEEDY_SHAPE STREQUAL "flash_next")
  message(FATAL_ERROR "SPEEDY_SHAPE must be flash_next or qwen4_35b, not '${SPEEDY_SHAPE}'")
endif()
add_library(mtl_rt STATIC src/mtl_rt.mm src/ref_quant.cpp src/gguf_lite.cpp src/gguf_geometry_ref.cpp)
target_include_directories(mtl_rt PUBLIC src ${SPEEDY_ROOT}/third_party/ggml ${SPEEDY_ROOT}/include)
target_compile_options(mtl_rt PRIVATE $<$<COMPILE_LANGUAGE:OBJCXX>:-fobjc-arc>)
target_compile_definitions(mtl_rt PRIVATE
  SPEEDY_GGML_COMMON_DEFAULT="${GGML_COMMON}"
  SPEEDY_METAL_KERNELS_DEFAULT="${CMAKE_CURRENT_SOURCE_DIR}/kernels")
target_link_libraries(mtl_rt PUBLIC "-framework Metal" "-framework Foundation")

file(GLOB SPEEDY_METAL_TESTS CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/tests/*.cpp)
list(REMOVE_ITEM SPEEDY_METAL_TESTS ${CMAKE_CURRENT_SOURCE_DIR}/tests/runtime_hello.cpp)
foreach(src ${SPEEDY_METAL_TESTS})
  get_filename_component(t ${src} NAME_WE)
  add_executable(${t} ${src})
  target_link_libraries(${t} PRIVATE mtl_rt)
endforeach()

# ---- the device runtime and the engine (mac-design) ---------------------------------------------------------------
set(METAL_CPP_DIR "" CACHE PATH "metal-cpp headers (https://developer.apple.com/metal/cpp/), e.g. metal-cpp_26")
if(NOT EXISTS "${METAL_CPP_DIR}/Metal/Metal.hpp")
  message(STATUS "speedy metal: METAL_CPP_DIR is not set: the device runtime and the engine are not built")
  return()
endif()

add_library(speedy_gpu_metal STATIC src/gpu/runtime.cpp)
target_include_directories(speedy_gpu_metal BEFORE PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include/metal_compat
                           ${CMAKE_CURRENT_SOURCE_DIR}/include ${SPEEDY_ROOT}/include)
target_include_directories(speedy_gpu_metal SYSTEM PUBLIC ${METAL_CPP_DIR})
target_compile_definitions(speedy_gpu_metal PUBLIC SPEEDY_GPU_METAL=1)
target_link_libraries(speedy_gpu_metal PUBLIC "-framework Metal" "-framework Foundation" "-framework QuartzCore")

add_library(speedy_core_metal STATIC ${SPEEDY_ROOT}/src/core/graph.cpp)
target_link_libraries(speedy_core_metal PUBLIC speedy_gpu_metal)
add_executable(runtime_hello tests/runtime_hello.cpp)
target_link_libraries(runtime_hello PRIVATE speedy_core_metal)
enable_testing()
add_test(NAME runtime_hello COMMAND runtime_hello)

# The engine: ggml (the native expert formats' type traits and ggml-cpu) from a llama.cpp checkout at the commit the
# PC build pins (CMakeLists.txt: 3cf03257).
option(SPEEDY_METAL_ENGINE "Build the engine (speedy) for Metal" ON)
set(SPEEDY_GGML_DIR "" CACHE PATH "llama.cpp checkout at the pinned commit")
if(NOT SPEEDY_METAL_ENGINE)
  return()
endif()
if(NOT EXISTS "${SPEEDY_GGML_DIR}/ggml/CMakeLists.txt")
  message(FATAL_ERROR "SPEEDY_GGML_DIR='${SPEEDY_GGML_DIR}' is not a llama.cpp checkout")
endif()
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(GGML_STATIC ON CACHE BOOL "" FORCE)
set(GGML_METAL OFF CACHE BOOL "" FORCE)
set(GGML_BLAS OFF CACHE BOOL "" FORCE)
set(GGML_OPENMP OFF CACHE BOOL "" FORCE)
set(GGML_BACKEND_DL OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
add_subdirectory(${SPEEDY_GGML_DIR}/ggml ${CMAKE_BINARY_DIR}/ggml EXCLUDE_FROM_ALL)

set(S ${SPEEDY_ROOT}/src)
set(SPEEDY_METAL_HOST_SOURCES
  ${S}/core/device.cu ${S}/core/pinned.cu ${S}/platform/memory.cpp ${S}/core/graph.cpp ${S}/core/weights.cpp ${S}/core/layout.cpp
  ${S}/core/layer.cpp ${S}/core/session.cpp ${S}/core/expert_source.cpp ${S}/core/remote_experts.cpp ${S}/core/expert_cache.cpp
  ${S}/core/native_head.cpp ${S}/core/native_dense.cpp ${S}/core/verify.cpp ${S}/core/mtp.cpp
  ${S}/core/conversation_snapshot.cpp ${S}/core/conversation_state.cpp ${S}/core/conversation_memory.cpp
  ${S}/core/peer_experts.cpp ${S}/core/arch_defaults.cpp ${S}/core/vmm.cpp ${S}/core/conversation_file.cpp
  ${S}/core/lora.cpp ${S}/core/sdma_copy.cpp ${S}/core/tp.cpp ${S}/core/arena_shm.cpp
  ${S}/kernels/ngram.cpp ${S}/ngram/ple_reader.cpp ${S}/platform/direct_file.cpp
  ${S}/prefill/prefill.cpp
  ${S}/spec/suffix_drafter.cpp ${S}/spec/controller.cpp ${S}/spec/draft_policy.cpp ${S}/spec/draft_source.cpp
  ${S}/kernels/cpu/pool.cpp ${S}/kernels/cpu/expert_layout.cpp ${S}/kernels/cpu/native_expert.cpp
  ${S}/kernels/cpu/hadamard.cpp ${S}/kernels/cpu/tq_cpu.cpp)   # Gyro: the Hadamard rotation, the scalar trellis rows
set_source_files_properties(${S}/core/device.cu ${S}/core/pinned.cu ${DS4}/ds4_vision.cu ${DS4}/vendor/exl3.cu ${DS4}/vendor/moe_win.cu ${DS4}/vendor/sampler.cu
                            PROPERTIES LANGUAGE CXX)

# The kernel library: Metal implementations (src/engine/*.cpp) and, for every entry point not ported yet, a stub
# that stops the engine with the entry point's name (src/engine/stubs.cpp, generated by tools/gen_stubs.py).
file(GLOB SPEEDY_METAL_ENGINE_SOURCES CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/src/engine/*.cpp)

add_library(speedy_metal_host STATIC ${SPEEDY_METAL_HOST_SOURCES})
target_include_directories(speedy_metal_host PUBLIC ${SPEEDY_ROOT}/include ${S}/core ${SPEEDY_ROOT}/third_party/ggml
                           ${SPEEDY_GGML_DIR}/ggml/include ${SPEEDY_GGML_DIR}/ggml/src ${SPEEDY_GGML_DIR}/ggml/src/ggml-cpu)
target_compile_definitions(speedy_metal_host PUBLIC SPEEDY_NATIVE_EXPERTS=1 SPEEDY_VERSION="0.1.52-metal")
target_compile_options(speedy_metal_host PRIVATE -Wno-unused-parameter -Wno-deprecated-declarations)
target_link_libraries(speedy_metal_host PUBLIC speedy_gpu_metal ggml-cpu ggml-base)

add_library(speedy_metal_kernels STATIC ${SPEEDY_METAL_ENGINE_SOURCES})
target_include_directories(speedy_metal_kernels PRIVATE src ${SPEEDY_ROOT}/third_party/ggml)
target_compile_definitions(speedy_metal_kernels PRIVATE
  SPEEDY_GGML_COMMON_DEFAULT="${GGML_COMMON}" SPEEDY_METAL_KERNELS_DEFAULT="${CMAKE_CURRENT_SOURCE_DIR}/kernels"
  SPEEDY_METAL_ENGINE_KERNELS_DEFAULT="${CMAKE_CURRENT_SOURCE_DIR}/src/engine/msl"
  SPEEDY_METAL_DATA_DEFAULT="${SPEEDY_ROOT}/data")
target_link_libraries(speedy_metal_kernels PUBLIC speedy_metal_host mtl_rt)

add_executable(speedy ${S}/program/generate.cpp)
target_link_libraries(speedy PRIVATE speedy_metal_kernels speedy_metal_host speedy_metal_kernels)

# --- the DeepSeek engine on this Metal runtime (M5MAX-DEEPSEEK-PLAN.md, steps 3+).  The .cu sources are compiled as C++
# through include/metal_compat, which gives them CUDA's names over the Metal runtime; the kernel entry points they call are
# the Metal implementations in src/engine/* or the stubs from tools/gen_stubs.py that stop the engine with the name.
set(DS4 ${SPEEDY_ROOT}/src/dsv41)
# The DeepSeek engine's sources.  Every .cu compiles as C++ through include/metal_compat; the EXL3 legacy path is left out
# (the 2.25bpw text model never calls it) and the vision tower is included because ds4_model.cu references it.
set(SPEEDY_DS4_SOURCES
  ${DS4}/ds4_main.cpp ${CMAKE_CURRENT_SOURCE_DIR}/src/engine/ds4_finish.cpp ${DS4}/ds4_model.cu ${DS4}/ds4_gguf.cu ${DS4}/ds4_iq.cu ${DS4}/ds4_kernels.cu ${DS4}/ds4_tq.cu
  ${DS4}/ds4_vision.cu
  ${DS4}/vendor/exl3.cu ${DS4}/vendor/exl3_cpu.cpp ${DS4}/vendor/moe_win.cu ${DS4}/vendor/sampler.cu
  ${DS4}/ds4_gg_cpu.cpp ${DS4}/ds4_gguf_cpu.cpp ${DS4}/ds4_iq_cpu.cpp ${DS4}/ds4_tq_cpu.cpp ${DS4}/ds4_packinfo.cpp)
set_source_files_properties(
  ${DS4}/ds4_model.cu ${DS4}/ds4_gguf.cu ${DS4}/ds4_iq.cu ${DS4}/ds4_kernels.cu ${DS4}/ds4_tq.cu ${DS4}/ds4_vision.cu
  ${DS4}/vendor/exl3.cu ${DS4}/vendor/moe_win.cu ${DS4}/vendor/sampler.cu
  PROPERTIES LANGUAGE CXX)
list(APPEND SPEEDY_DS4_SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/src/engine/exl3_legacy_stub.cpp)   # v1.1.8 EXL3: absent on Metal
# The CPU lane for the experts the GPU does not hold (ggml-cpu's NEON row dots): without it every non-resident expert contributes
# zero and the residual stream stays the embedding (measured: layers 0-3 changed nothing, then random tokens).
set_source_files_properties(${DS4}/ds4_gg_cpu.cpp PROPERTIES COMPILE_DEFINITIONS "SPEEDY_DSV41_TQ_CPU=1")
# The DeepSeek engine's queue, residency and barrier rules (deferred command buffers, the second queue, the residency set shared with
# speedy::gpu, ...) live in mtl_rt.mm and gpu/runtime.cpp behind SPEEDY_DS4_RUNTIME.  speedy_ds4 compiles its own copy of these two
# files with it; the Qwen engine (speedy) and every other target keep the code of 0.2.7 (the macro is off there, so the files read
# exactly as they did).  The copies are linked as objects, so they win over the same symbols in the libraries.
add_library(ds4_rt_mm OBJECT src/mtl_rt_ds4.mm)   # the runtime DeepSeek was tested on (upstream dropped its DeepSeek code)
target_include_directories(ds4_rt_mm PRIVATE src ${SPEEDY_ROOT}/third_party/ggml ${SPEEDY_ROOT}/include)
target_compile_options(ds4_rt_mm PRIVATE $<$<COMPILE_LANGUAGE:OBJCXX>:-fobjc-arc>)
target_compile_definitions(ds4_rt_mm PRIVATE SPEEDY_DS4_RUNTIME=1 SPEEDY_GGML_COMMON_DEFAULT="${GGML_COMMON}"
  SPEEDY_METAL_KERNELS_DEFAULT="${CMAKE_CURRENT_SOURCE_DIR}/kernels")
add_library(ds4_rt_gpu OBJECT src/gpu/runtime_ds4.cpp)   # as ds4_rt_mm: the runtime DeepSeek was tested on
target_include_directories(ds4_rt_gpu BEFORE PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include/metal_compat
                           ${CMAKE_CURRENT_SOURCE_DIR}/include ${SPEEDY_ROOT}/include)
target_include_directories(ds4_rt_gpu SYSTEM PRIVATE ${METAL_CPP_DIR})
target_compile_definitions(ds4_rt_gpu PRIVATE SPEEDY_DS4_RUNTIME=1 SPEEDY_GPU_METAL=1)
add_executable(speedy_ds4 ${SPEEDY_DS4_SOURCES} $<TARGET_OBJECTS:ds4_rt_mm> $<TARGET_OBJECTS:ds4_rt_gpu>)
target_include_directories(speedy_ds4 PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/include/metal_compat ${SPEEDY_ROOT}/include ${DS4} ${CMAKE_CURRENT_SOURCE_DIR}/src
  ${SPEEDY_ROOT}/third_party/ggml ${SPEEDY_GGML_DIR}/ggml/include ${SPEEDY_GGML_DIR}/ggml/src ${SPEEDY_GGML_DIR}/ggml/src/ggml-cpu)
target_compile_definitions(speedy_ds4 PRIVATE SPEEDY_METAL=1)   # the real host CPU lane (ds4_gg_cpu.cpp)
target_compile_options(speedy_ds4 PRIVATE -Wno-unused-parameter -Wno-deprecated-declarations -Wno-implicit-function-declaration)
target_link_libraries(speedy_ds4 PRIVATE speedy_metal_kernels speedy_metal_host)
# The commit the binary was built from, readable with --version (the root CMakeLists does the same for the CUDA and HIP builds):
# -DSPEEDY_BUILD_ID=..., else BUILD_ID beside the sources (a git archive has no .git), else git, else "unknown".
if(NOT SPEEDY_BUILD_ID AND EXISTS ${SPEEDY_ROOT}/BUILD_ID)
  file(STRINGS ${SPEEDY_ROOT}/BUILD_ID SPEEDY_BUILD_ID LIMIT_COUNT 1)
endif()
if(NOT SPEEDY_BUILD_ID)
  execute_process(COMMAND git -C ${SPEEDY_ROOT} rev-parse --short=9 HEAD OUTPUT_VARIABLE SPEEDY_BUILD_ID OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
endif()
if(NOT SPEEDY_BUILD_ID)
  set(SPEEDY_BUILD_ID unknown)
endif()
set_source_files_properties(${DS4}/ds4_main.cpp PROPERTIES COMPILE_DEFINITIONS "DS4_BUILD_ID=\"${SPEEDY_BUILD_ID}\"")
# -DSPEEDY_DS4_VERSION=0.1.53-metal: the version this DeepSeek engine reports, when its package is released apart from the Qwen engine's
if(SPEEDY_DS4_VERSION)
  set_source_files_properties(${DS4}/ds4_main.cpp PROPERTIES COMPILE_OPTIONS "-USPEEDY_VERSION;-DSPEEDY_VERSION=\"${SPEEDY_DS4_VERSION}\"")
endif()

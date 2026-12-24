# engine/src/inkling2/metal/CMakeLists.txt - Apple Silicon Metal backend plugin for speedy-inkling
# MIT License - Copyright (c) 2026 Strata contributors

enable_language(OBJCXX)
set(CMAKE_OBJCXX_STANDARD 20)
set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)

set(_ink_eng_root "${CMAKE_CURRENT_SOURCE_DIR}/../../..")
set(_ink_gen_hdr "${CMAKE_CURRENT_BINARY_DIR}/ink_metal_embedded_shaders.h")

find_package(Python3 REQUIRED COMPONENTS Interpreter)

add_custom_command(
  OUTPUT "${_ink_gen_hdr}"
  COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/embed_shaders.py"
          "${CMAKE_CURRENT_SOURCE_DIR}" "${_ink_gen_hdr}"
  DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/embed_shaders.py"
    "${CMAKE_CURRENT_SOURCE_DIR}/ink_metal_iq_grids.metal"
    "${CMAKE_CURRENT_SOURCE_DIR}/ink_metal_codecs.metal"
    "${CMAKE_CURRENT_SOURCE_DIR}/ink_metal_ops.metal"
    "${CMAKE_CURRENT_SOURCE_DIR}/ink_metal_dspark.metal"
    "${CMAKE_CURRENT_SOURCE_DIR}/ink_metal_dflash2.metal"
    "${CMAKE_CURRENT_SOURCE_DIR}/ink_metal_vision.metal"
    "${CMAKE_CURRENT_SOURCE_DIR}/ink_metal_mpp.metal"
  COMMENT "Embedding Inkling-2-Mini Metal shaders"
)

add_library(speedy_inkling_metal STATIC
  "${CMAKE_CURRENT_SOURCE_DIR}/ink_metal_backend.mm"
  "${_ink_eng_root}/metal/src/mtl_rt.mm"
  "${_ink_gen_hdr}"
)
target_include_directories(speedy_inkling_metal PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}"
  "${CMAKE_CURRENT_BINARY_DIR}"
  "${_ink_eng_root}/include"
  "${_ink_eng_root}/src/hy4flash/run"
  "${_ink_eng_root}/metal/src"
  "${_ink_eng_root}/third_party/stb"
)
target_compile_definitions(speedy_inkling_metal PRIVATE
  INK_METAL_EMBEDDED_SHADERS=1
  INK_METAL_HAS_MPP_SRC=1
  SPEEDY_GGML_COMMON_DEFAULT=""
  SPEEDY_METAL_KERNELS_DEFAULT=""
)
target_compile_options(speedy_inkling_metal PRIVATE -O3 -fobjc-arc)
target_link_libraries(speedy_inkling_metal PUBLIC speedy_ink_zstd_dec
  "-framework Metal" "-framework Foundation" "-framework MetalPerformanceShaders")

target_compile_definitions(speedy_inkling_core PUBLIC INKLING_ENABLE_METAL=1)
target_link_libraries(speedy-inkling PRIVATE speedy_inkling_metal)

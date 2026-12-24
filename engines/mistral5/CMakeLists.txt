# Speedy engine part `mistral5` (Mistral 5 Nano 95B-A7B, GGUF arch nemochonk): Speedy's native NemoChonk engine (MIT, LICENSE and UPSTREAM.txt
# in this directory).  The executable is speedy-mistral5; with -DSPEEDY_ONE_PART=mistral5 (engines/one) it becomes the one-engine part
# (entry speedy_entry_mistral5).
#
#   cmake -S engines/mistral5 -B build-mistral5 -G Ninja -DCMAKE_CUDA_ARCHITECTURES=86 && cmake --build build-mistral5
#   ctest --test-dir build-mistral5      (the unit tests need a CUDA card; without one they are skipped)
cmake_minimum_required(VERSION 3.24)
project(speedy_mistral5 LANGUAGES CXX)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 86 CACHE STRING "")
endif()
option(SPEEDY_BUILD_TESTS "Build the unit tests" ON)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
if(MSVC AND NOT DEFINED CMAKE_CUDA_RUNTIME_LIBRARY)
  set(CMAKE_CUDA_RUNTIME_LIBRARY Shared)      # one cudart: the static one and cuBLAS's clash with CUDA 12 / 13
endif()
enable_language(CUDA)
find_package(Threads REQUIRED)
find_package(CUDAToolkit REQUIRED)

get_filename_component(_root ${CMAKE_CURRENT_SOURCE_DIR}/../.. ABSOLUTE)
set(_nc src/nemochonk)
set(_srcs ${_nc}/nc_cpu_mxfp4.cpp ${_nc}/nc_kernels.cu ${_nc}/nc_kquant_kernels.cu ${_nc}/nc_engine.cu ${_root}/src/spec/suffix_drafter.cpp)
# AVX2 only in the files chosen at run time: the rest runs on any x86-64 CPU
set(_x86 OFF)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
  set(_x86 ON)
  list(APPEND _srcs ${_nc}/nc_cpu_mxfp4_avx2.cpp ${_nc}/nc_sk_dispatch.cpp src/quant/sk_codecs_base.cpp src/quant/x86/sk_codecs_avx2.cpp)
else()
  list(APPEND _srcs src/quant/sk_codecs.cpp)
endif()
add_library(mistral5_core STATIC ${_srcs})
target_include_directories(mistral5_core PUBLIC ${_nc} include ${CMAKE_CURRENT_SOURCE_DIR} ${_root}/include PRIVATE src/quant)
target_link_libraries(mistral5_core PUBLIC CUDA::cudart CUDA::cublas Threads::Threads)
if(_x86)
  target_compile_definitions(mistral5_core PRIVATE NC_HAVE_AVX2_TU=1 SPEEDY_SK_X86_TIERS=1)
  if(MSVC)
    set_source_files_properties(${_nc}/nc_cpu_mxfp4_avx2.cpp src/quant/x86/sk_codecs_avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
  else()
    set_source_files_properties(${_nc}/nc_cpu_mxfp4_avx2.cpp PROPERTIES COMPILE_OPTIONS "-O3;-mavx2;-mfma;-mf16c")
    set_source_files_properties(src/quant/sk_codecs_base.cpp PROPERTIES
                                COMPILE_OPTIONS "-O3;-ffp-contract=off;-mno-avx;-mno-avx2;-mno-fma;-mno-f16c")
    set_source_files_properties(src/quant/x86/sk_codecs_avx2.cpp PROPERTIES COMPILE_OPTIONS "-O3;-mavx2;-mfma;-mf16c;-ffp-contract=off")
  endif()
endif()
target_compile_options(mistral5_core PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math --expt-relaxed-constexpr>
                       $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<CXX_COMPILER_ID:MSVC>>>:-O3>)

add_executable(speedy-mistral5 ${_nc}/nc_main.cpp)
target_link_libraries(speedy-mistral5 PRIVATE mistral5_core)
if(MSVC)
  target_sources(speedy-mistral5 PRIVATE ${_root}/cmake/speedy-utf8.manifest)   # paths with any letters, as in the engine
endif()

if(SPEEDY_BUILD_TESTS)
  enable_testing()
  add_executable(nc_unit_test ${_nc}/nc_unit_test.cpp)
  target_link_libraries(nc_unit_test PRIVATE mistral5_core)
  add_test(NAME mistral5_unit_test COMMAND nc_unit_test)
  set_tests_properties(mistral5_unit_test PROPERTIES SKIP_RETURN_CODE 77 LABELS gpu)
endif()

include(${_root}/cmake/one_engine_part.cmake)
speedy_one_part(speedy-mistral5)

# This folder builds alone: nothing outside it is included but the system, CUDA and the Windows SDK (tools/ci/engine_border.py).
# The fast core of one model, FC_MODEL (two cards, or one; all models in one program: models/CMakeLists.txt): a part of the one-engine speedy with its own flags (engines/one), or
# alone:  cmake -S src/fastcore -B build-fc2 -G Ninja -DCMAKE_CUDA_ARCHITECTURES=86  ->  build-fc2/speedy-fastcore
# Windows (x64 developer prompt of Visual Studio 2022, CUDA 13.0): the same line with -DSPEEDY_PORTABLE=ON
# -DCMAKE_CUDA_RUNTIME_LIBRARY=Shared  ->  speedy-fastcore.exe, a program of its own: the one-engine link needs GNU tools
cmake_minimum_required(VERSION 3.24)
option(SPEEDY_PORTABLE "build for other PCs: static MSVC runtime (the rest of the core asks for no CPU features)" OFF)
if(WIN32 AND SPEEDY_PORTABLE)
  set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded")
endif()
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 86 CACHE STRING "")
endif()
project(speedy_fastcore LANGUAGES CXX CUDA)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CUDA_STANDARD 20)
set(FC_MODEL Qwen4_35B CACHE STRING "the model it is compiled for, a struct of include/speedy/fastcore/shape.hpp")
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} --use_fast_math -lineinfo --expt-relaxed-constexpr")
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)
string(REPLACE ";" "," _archs "${CMAKE_CUDA_ARCHITECTURES}")
file(GLOB _src CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/*.cu ${CMAKE_CURRENT_SOURCE_DIR}/*.cpp ${CMAKE_CURRENT_SOURCE_DIR}/kernels/*.cu
     ${CMAKE_CURRENT_SOURCE_DIR}/grammar/*.cpp)
add_executable(speedy-fastcore ${_src})
# FC_GEMM_SRC_HASH: the key of the table that picks the INT8 products' block shapes on a card; change it when gemm.cu,
# gemv.cuh or q8_layout.h change what a shape computes or costs
target_compile_definitions(speedy-fastcore PRIVATE FC_MODEL=${FC_MODEL} FC_CUDA_ARCHS="${_archs}" FC_GEMM_SRC_HASH="9a412eb4ba0c9538")
target_include_directories(speedy-fastcore PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(speedy-fastcore PRIVATE CUDA::cudart CUDA::cuda_driver Threads::Threads ${CMAKE_DL_LIBS})
if(MSVC)
  # standard preprocessor and __cplusplus, UTF-8 sources, large objects; CUDA files hand the same to the host compiler
  foreach(_f /bigobj /EHsc /utf-8 /Zc:__cplusplus /Zc:preprocessor)
    target_compile_options(speedy-fastcore PRIVATE $<$<COMPILE_LANGUAGE:CXX>:${_f}> $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=${_f}>)
  endforeach()
  target_compile_definitions(speedy-fastcore PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS _USE_MATH_DEFINES)
  target_link_libraries(speedy-fastcore PRIVATE dxgi psapi shell32 winmm)
  target_sources(speedy-fastcore PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/cmake/speedy-utf8.manifest)  # paths with any letters, as in the engine
  return()  # (no part of the one-engine link)
endif()
set(FC_OUTPUT speedy-fastcore CACHE STRING "name of the file (several models in one program: one each)")
set_target_properties(speedy-fastcore PROPERTIES OUTPUT_NAME ${FC_OUTPUT})
if(SPEEDY_ONE_PART)   # engines/one links it with the other engines: that build's own tools, which are not in this folder
  include(${CMAKE_CURRENT_SOURCE_DIR}/../../cmake/one_engine_part.cmake)
  speedy_one_part(speedy-fastcore)
endif()

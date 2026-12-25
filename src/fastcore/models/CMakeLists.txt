# speedy-fastcore for every model of include/speedy/fastcore/shape.hpp in one program (Linux: the link needs GNU tools):
#   cmake -S src/fastcore/models -B build-fc -G Ninja -DCMAKE_CUDA_ARCHITECTURES=86  ->  build-fc/speedy-fastcore
# One model alone, also on Windows: src/fastcore with -DFC_MODEL=Qwen4_35B (default) or Qwen38_FlashNext
cmake_minimum_required(VERSION 3.24)
project(speedy_fastcore_models LANGUAGES CXX)
include(ExternalProject)
find_package(Python3 REQUIRED COMPONENTS Interpreter)
find_program(SPEEDY_OBJCOPY NAMES objcopy REQUIRED)
set(CMAKE_CXX_STANDARD 20)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 86)
endif()
set(FC_JOBS 8 CACHE STRING "parallel jobs of one model's build")
get_filename_component(_fc ${CMAKE_CURRENT_SOURCE_DIR}/.. ABSOLUTE)
get_filename_component(_root ${_fc}/../.. ABSOLUTE)   # tools/one, the link tools of the one-engine build
string(REPLACE ";" "|" _archs "${CMAKE_CUDA_ARCHITECTURES}")
set(_compilers)
foreach(_v CMAKE_CUDA_COMPILER CMAKE_CXX_COMPILER CMAKE_CUDA_RUNTIME_LIBRARY)
  if(DEFINED ${_v})
    list(APPEND _compilers "-D${_v}=${${_v}}")
  endif()
endforeach()
set(_parts)
set(_lazy)
set(_before)
foreach(_m fastcore=Qwen4_35B fastcore_flash_next=Qwen38_FlashNext)
  string(REPLACE "=" ";" _m ${_m})
  list(GET _m 0 _tag)
  list(GET _m 1 _model)
  set(_bin ${CMAKE_BINARY_DIR}/${_tag})
  ExternalProject_Add(part_${_tag} SOURCE_DIR ${_fc} BINARY_DIR ${_bin} LIST_SEPARATOR |
    CMAKE_ARGS -DCMAKE_BUILD_TYPE=${CMAKE_BUILD_TYPE} -DCMAKE_CUDA_ARCHITECTURES=${_archs} ${_compilers} -DFC_MODEL=${_model} -DSPEEDY_ONE_PART=${_tag} -DFC_OUTPUT=${_tag}
               -DCMAKE_CXX_FLAGS=-fno-gnu-unique -DCMAKE_CUDA_FLAGS=-Xcompiler=-fno-gnu-unique
    BUILD_COMMAND ${CMAKE_COMMAND} --build ${_bin} --parallel ${FC_JOBS} INSTALL_COMMAND "" BUILD_ALWAYS ON DEPENDS ${_before}
    BUILD_BYPRODUCTS ${_bin}/${_tag}.part.o)
  set(_before part_${_tag})
  list(APPEND _parts ${_bin}/${_tag}.part.o)
  list(APPEND _lazy --lazy-init ${_tag}.part.o=${_tag})
endforeach()
add_library(fastcore_main OBJECT main.cpp)
target_include_directories(fastcore_main PRIVATE ${_fc}/include)
add_custom_command(OUTPUT ${CMAKE_BINARY_DIR}/speedy-fastcore
  COMMAND ${Python3_EXECUTABLE} ${_root}/tools/one/final_link.py --cxx ${CMAKE_CXX_COMPILER} --out ${CMAKE_BINARY_DIR}/speedy-fastcore
          --objcopy ${SPEEDY_OBJCOPY} ${_lazy} $<TARGET_OBJECTS:fastcore_main> -- ${_parts}
  DEPENDS fastcore_main $<TARGET_OBJECTS:fastcore_main> ${_parts} COMMAND_EXPAND_LISTS)
add_custom_target(fastcore_models ALL DEPENDS ${CMAKE_BINARY_DIR}/speedy-fastcore)

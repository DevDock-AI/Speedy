# The one-engine strata: ONE executable with every engine of this commit, chosen at start from the model file's header.
#
#   cmake -S engines/one -B build-one -G Ninja -DCMAKE_CUDA_ARCHITECTURES=86
#   cmake --build build-one            ->  build-one/strata (+ the strata-inkling link to it)
#
# Each engine is built by its own normal configure of this source tree (an ExternalProject per part), with
# -DSTRATA_ONE_PART=<name>, so its kernels and constants are exactly those of the stand-alone executable of the same
# flags: flash_next (default shape), qwen4_35b (-DSTRATA_SHAPE=qwen4_35b), inkling (engines/inkling2/src/inkling2),
# dsv41 (DeepSeek-V4.1-Flash, src/dsv41, -DSTRATA_BUILD_DSV41=ON as packaging/build_dsv41_cuda.sh),
# glm53 (GLM-5.3-Flash: Project Maya's GLM engine vendored in engines/glm53, its own configure).
# src/program/one_main.cpp then picks the part per run.  Linux / GNU ld only (cmake/one_engine_part.cmake).
cmake_minimum_required(VERSION 3.24)
project(strata_one LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
include(ExternalProject)
find_package(Python3 REQUIRED COMPONENTS Interpreter)

get_filename_component(_root ${CMAKE_CURRENT_SOURCE_DIR}/../.. ABSOLUTE)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  message(FATAL_ERROR "set -DCMAKE_CUDA_ARCHITECTURES (e.g. 86, or the release list)")
endif()
# The Qwen parts' flags: the release build's (.github/workflows/release.yml FLAGS) unless given.
set(STRATA_ONE_FLAGS "-DSTRATA_ENABLE_CUDA=ON;-DSTRATA_PORTABLE=ON;-DSTRATA_MMQ_KQUANTS=ON;-DSTRATA_MMQ_TQ_OVERLAY=ON;-DSTRATA_NATIVE_EXPERTS=ON;-DSTRATA_Q6K_EXPERTS=ON"
    CACHE STRING "CMake flags of the Qwen engine parts (;-list)")
set(STRATA_ONE_DSV41_FLAGS "-DSTRATA_ENABLE_CUDA=ON;-DSTRATA_PORTABLE=ON;-DSTRATA_NATIVE_EXPERTS=ON;-DSTRATA_BUILD_DSV41=ON"
    CACHE STRING "CMake flags of the DeepSeek-V4.1 part (;-list)")
set(STRATA_ONE_INK_FLAGS "-DSTRATA_ENABLE_CUDA=ON" CACHE STRING "CMake flags of the Inkling part (;-list)")
set(STRATA_ONE_GLM53_FLAGS "-DMAYA_ENABLE_CUDA=ON;-DMAYA_PORTABLE=ON;-DMAYA_BUILD_TESTS=OFF"
    CACHE STRING "CMake flags of the GLM-5.3-Flash part (engines/glm53, ;-list)")
# the llama.cpp checkout (pinned commit, third_party/ggml/VERSION.txt) the glm53 part takes ggml from; empty: the part
# fetches the pinned commit at configure time (MAYA_GGML_DIR)
set(STRATA_ONE_GGML_DIR "" CACHE PATH "llama.cpp checkout for the glm53 part's ggml (empty: fetch the pinned commit)")
set(STRATA_ONE_JOBS "" CACHE STRING "Parallel jobs of each part's build (empty: the generator's default)")
# -fno-gnu-unique: g++ gives the static locals of inline functions and template statics STB_GNU_UNIQUE binding, which
# objcopy cannot make local; the final link would then merge them across parts (one part reading another part's
# cached value).  Plain weak binding is localised like every other symbol.  Binding only: the machine code is the same.
set(_common -DCMAKE_BUILD_TYPE=${CMAKE_BUILD_TYPE} "-DCMAKE_CUDA_ARCHITECTURES=${CMAKE_CUDA_ARCHITECTURES}" -DSTRATA_BUILD_TESTS=OFF
            "-DCMAKE_CXX_FLAGS=-fno-gnu-unique ${CMAKE_CXX_FLAGS}" "-DCMAKE_CUDA_FLAGS=-Xcompiler=-fno-gnu-unique ${CMAKE_CUDA_FLAGS}")
foreach(_v CMAKE_CUDA_COMPILER CMAKE_C_COMPILER CMAKE_CXX_COMPILER CMAKE_CUDA_RUNTIME_LIBRARY STRATA_KEEP_SYMBOLS)
  if(DEFINED ${_v})
    list(APPEND _common "-D${_v}=${${_v}}")
  endif()
endforeach()
set(_jobs)
if(STRATA_ONE_JOBS)
  set(_jobs --parallel ${STRATA_ONE_JOBS})
endif()

# name, source dir, target, output file, extra flags
set(_parts flash_next qwen4_35b inkling dsv41 glm53)
set(_src_flash_next ${_root})
set(_tgt_flash_next strata)
set(_flags_flash_next ${STRATA_ONE_FLAGS} -DSTRATA_SHAPE=flash_next)
set(_src_qwen4_35b ${_root})
set(_tgt_qwen4_35b strata)
set(_flags_qwen4_35b ${STRATA_ONE_FLAGS} -DSTRATA_SHAPE=qwen4_35b)
set(_src_inkling ${_root}/engines/inkling2/src/inkling2)
set(_tgt_inkling strata-inkling)
set(_flags_inkling ${STRATA_ONE_INK_FLAGS} "-DSTRATA_INK_CUDA_ARCHS=${CMAKE_CUDA_ARCHITECTURES}")

set(_src_dsv41 ${_root})
set(_tgt_dsv41 strata-dsv41)
set(_flags_dsv41 ${STRATA_ONE_DSV41_FLAGS})

set(_src_glm53 ${_root}/engines/glm53)
set(_tgt_glm53 strata-glm53)
set(_flags_glm53 ${STRATA_ONE_GLM53_FLAGS})
if(STRATA_ONE_GGML_DIR)
  list(APPEND _flags_glm53 "-DMAYA_GGML_DIR=${STRATA_ONE_GGML_DIR}")
endif()

set(_part_files)
set(_prev)
foreach(_p IN LISTS _parts)
  set(_bin ${CMAKE_BINARY_DIR}/part-${_p})
  set(_out ${_bin}/${_tgt_${_p}}.part.o)
  ExternalProject_Add(part_${_p}
    SOURCE_DIR ${_src_${_p}}
    BINARY_DIR ${_bin}
    CMAKE_ARGS ${_common} ${_flags_${_p}} -DSTRATA_ONE_PART=${_p}
    BUILD_COMMAND ${CMAKE_COMMAND} --build ${_bin} --target ${_tgt_${_p}} ${_jobs}
    INSTALL_COMMAND ""
    BUILD_ALWAYS ON
    BUILD_BYPRODUCTS ${_out} ${_out}.link
    USES_TERMINAL_BUILD ON
    DEPENDS ${_prev})   # one part at a time: each build is parallel inside
  set(_prev part_${_p})
  list(APPEND _part_files ${_out})
endforeach()

execute_process(COMMAND git -C ${_root} rev-parse HEAD OUTPUT_VARIABLE _rev OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
if(NOT _rev)
  set(_rev unknown)
endif()
add_library(strata_one_main OBJECT ${_root}/src/program/one_main.cpp)
target_include_directories(strata_one_main PRIVATE ${_root}/include)
target_compile_definitions(strata_one_main PRIVATE STRATA_ONE_REVISION="${_rev}")

find_program(STRATA_OBJCOPY NAMES objcopy REQUIRED)
# glm53's static initializers (102 CUDA module registrations, ~86 MB of kernels) run only when the glm53 part is picked:
# with the Qwen parts' CUDA_MODULE_LOADING=EAGER they were loaded into every GPU context of every engine
add_custom_command(OUTPUT ${CMAKE_BINARY_DIR}/strata
  COMMAND ${Python3_EXECUTABLE} ${_root}/tools/one/final_link.py --cxx ${CMAKE_CXX_COMPILER} --out ${CMAKE_BINARY_DIR}/strata
          --objcopy ${STRATA_OBJCOPY} --lazy-init strata-glm53.part.o=glm53
          --alias strata-inkling $<TARGET_OBJECTS:strata_one_main> -- ${_part_files}
  DEPENDS strata_one_main $<TARGET_OBJECTS:strata_one_main> ${_part_files} part_flash_next part_qwen4_35b part_inkling part_dsv41 part_glm53
          ${_root}/tools/one/final_link.py
  COMMAND_EXPAND_LISTS
  COMMENT "Linking the one-engine strata (flash_next + qwen4_35b + inkling + dsv41 + glm53)")
add_custom_target(strata_one ALL DEPENDS ${CMAKE_BINARY_DIR}/strata)

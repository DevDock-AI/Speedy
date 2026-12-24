# The one-engine speedy: ONE executable with every engine of this commit, chosen at start from the model file's header.
#
#   cmake -S engines/one -B build-one -G Ninja -DCMAKE_CUDA_ARCHITECTURES=86
#   cmake --build build-one            ->  build-one/speedy (+ the speedy-inkling link to it)
#
# Each engine is built by its own normal configure of this source tree (an ExternalProject per part), with
# -DSPEEDY_ONE_PART=<name>, so its kernels and constants are exactly those of the stand-alone executable of the same
# flags: flash_next (default shape), qwen4_35b (-DSPEEDY_SHAPE=qwen4_35b), inkling (engines/inkling2/src/inkling2),
# dsv41 (DeepSeek-V4.1-Flash, src/dsv41, -DSPEEDY_BUILD_DSV41=ON as packaging/build_dsv41_cuda.sh),
# glm53 (GLM-5.3-Flash: Project Maya's GLM engine vendored in engines/glm53, its own configure).
# mistral5 (Mistral 5 Nano: engines/mistral5, its own configure).
# src/program/one_main.cpp then picks the part per run.  Linux / GNU ld only (cmake/one_engine_part.cmake).
cmake_minimum_required(VERSION 3.24)
include(${CMAKE_CURRENT_LIST_DIR}/../../cmake/oldnames.cmake)   # an earlier version's build folder keeps its choices
project(speedy_one LANGUAGES CXX)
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
set(SPEEDY_ONE_FLAGS "-DSPEEDY_ENABLE_CUDA=ON;-DSPEEDY_PORTABLE=ON;-DSPEEDY_MMQ_KQUANTS=ON;-DSPEEDY_MMQ_TQ_OVERLAY=ON;-DSPEEDY_NATIVE_EXPERTS=ON;-DSPEEDY_Q6K_EXPERTS=ON"
    CACHE STRING "CMake flags of the Qwen engine parts (;-list)")
set(SPEEDY_ONE_DSV41_FLAGS "-DSPEEDY_ENABLE_CUDA=ON;-DSPEEDY_PORTABLE=ON;-DSPEEDY_NATIVE_EXPERTS=ON;-DSPEEDY_BUILD_DSV41=ON"
    CACHE STRING "CMake flags of the DeepSeek-V4.1 part (;-list)")
set(SPEEDY_ONE_INK_FLAGS "-DSPEEDY_ENABLE_CUDA=ON" CACHE STRING "CMake flags of the Inkling part (;-list)")
set(SPEEDY_ONE_GLM53_FLAGS "-DMAYA_ENABLE_CUDA=ON;-DMAYA_PORTABLE=ON;-DMAYA_BUILD_TESTS=OFF"
    CACHE STRING "CMake flags of the GLM-5.3-Flash part (engines/glm53, ;-list)")
# the llama.cpp checkout (pinned commit, third_party/ggml/VERSION.txt) the glm53 part takes ggml from; empty: the part
# fetches the pinned commit at configure time (MAYA_GGML_DIR)
set(SPEEDY_ONE_GGML_DIR "" CACHE PATH "llama.cpp checkout for the glm53 part's ggml (empty: fetch the pinned commit)")
set(SPEEDY_ONE_JOBS "" CACHE STRING "Parallel jobs of each part's build (empty: the generator's default)")
option(SPEEDY_ONE_DROP_OBJECTS "Delete each part's object files once it is linked (less disk; a second build compiles everything again)" OFF)
# -fno-gnu-unique: g++ gives the static locals of inline functions and template statics STB_GNU_UNIQUE binding, which
# objcopy cannot make local; the final link would then merge them across parts (one part reading another part's
# cached value).  Plain weak binding is localised like every other symbol.  Binding only: the machine code is the same.
# several card types ("89;120") go to the parts as "89|120" (LIST_SEPARATOR below makes it a list again): inside the ;-list of
# CMAKE_ARGS everything behind the first one was lost
string(REPLACE ";" "|" _archs "${CMAKE_CUDA_ARCHITECTURES}")
set(_common -DCMAKE_BUILD_TYPE=${CMAKE_BUILD_TYPE} "-DCMAKE_CUDA_ARCHITECTURES=${_archs}" -DSPEEDY_BUILD_TESTS=OFF
            "-DCMAKE_CXX_FLAGS=-fno-gnu-unique ${CMAKE_CXX_FLAGS}" "-DCMAKE_CUDA_FLAGS=-Xcompiler=-fno-gnu-unique ${CMAKE_CUDA_FLAGS}")
foreach(_v CMAKE_CUDA_COMPILER CMAKE_C_COMPILER CMAKE_CXX_COMPILER CMAKE_CUDA_RUNTIME_LIBRARY SPEEDY_KEEP_SYMBOLS)
  if(DEFINED ${_v})
    list(APPEND _common "-D${_v}=${${_v}}")
  endif()
endforeach()
set(_jobs)
if(SPEEDY_ONE_JOBS)
  set(_jobs --parallel ${SPEEDY_ONE_JOBS})
endif()

# name, source dir, target, output file, extra flags
set(_parts flash_next qwen4_35b inkling dsv41 glm53 mistral5 mistral5_fast muse fastcore fastcore_flash_next)
# the new parts' kernels use matrix instructions that RTX 20 cards (sm_75) do not have: a program for them is built without these parts
set(_new_parts ON)
foreach(_a IN LISTS CMAKE_CUDA_ARCHITECTURES)
  if(_a MATCHES "^([0-9]+)" AND CMAKE_MATCH_1 LESS 80)
    set(_new_parts OFF)
  endif()
endforeach()
if(NOT _new_parts)
  message(STATUS "A card older than RTX 30 is in ${CMAKE_CUDA_ARCHITECTURES}: without the fast core, Muse and the fast Mistral engine")
  list(REMOVE_ITEM _parts mistral5_fast muse fastcore fastcore_flash_next)
endif()
set(_src_flash_next ${_root})
set(_tgt_flash_next speedy)
set(_flags_flash_next ${SPEEDY_ONE_FLAGS} -DSPEEDY_SHAPE=flash_next)
set(_src_qwen4_35b ${_root})
set(_tgt_qwen4_35b speedy)
set(_flags_qwen4_35b ${SPEEDY_ONE_FLAGS} -DSPEEDY_SHAPE=qwen4_35b)
set(_src_inkling ${_root}/engines/inkling2/src/inkling2)
set(_tgt_inkling speedy-inkling)
set(_flags_inkling ${SPEEDY_ONE_INK_FLAGS} "-DSPEEDY_INK_CUDA_ARCHS=${_archs}")

set(_src_dsv41 ${_root})
set(_tgt_dsv41 speedy-dsv41)
set(_flags_dsv41 ${SPEEDY_ONE_DSV41_FLAGS})

set(_src_glm53 ${_root}/engines/glm53)
set(_tgt_glm53 speedy-glm53)
set(_flags_glm53 ${SPEEDY_ONE_GLM53_FLAGS})
if(SPEEDY_ONE_GGML_DIR)
  list(APPEND _flags_glm53 "-DMAYA_GGML_DIR=${SPEEDY_ONE_GGML_DIR}")
endif()

set(_src_mistral5 ${_root}/engines/mistral5)
set(_tgt_mistral5 speedy-mistral5)
set(_flags_mistral5)

# Mistral 5 Nano on two cards: the fast engine; mistral5 is what runs where it does not fit
set(_src_mistral5_fast ${_root}/src/fastcore/mistral5_serve)
set(_tgt_mistral5_fast speedy-mistral5-fast)
set(_flags_mistral5_fast)

# Muse Glimmer 1.5 on two cards: runs only with --engine muse
set(_src_muse ${_root}/src/fastcore/muse_serve)
set(_tgt_muse speedy-muse)
set(_flags_muse)

# the fast core, a part per model: runs only with --engine fastcore, which picks the part by the model file
set(_src_fastcore ${_root}/src/fastcore)
set(_tgt_fastcore speedy-fastcore)
set(_flags_fastcore -DFC_MODEL=Qwen4_35B)
set(_src_fastcore_flash_next ${_root}/src/fastcore)
set(_tgt_fastcore_flash_next speedy-fastcore)
set(_file_fastcore_flash_next speedy-fastcore-flash-next)
set(_flags_fastcore_flash_next -DFC_MODEL=Qwen38_FlashNext -DFC_OUTPUT=${_file_fastcore_flash_next})

set(_part_files)
set(_part_targets)
set(_prev)
foreach(_p IN LISTS _parts)
  set(_bin ${CMAKE_BINARY_DIR}/part-${_p})
  if(NOT _file_${_p})
    set(_file_${_p} ${_tgt_${_p}})
  endif()
  set(_out ${_bin}/${_file_${_p}}.part.o)
  set(_drop)
  if(SPEEDY_ONE_DROP_OBJECTS)
    set(_drop COMMAND ${Python3_EXECUTABLE} ${_root}/tools/one/drop_objects.py ${_bin} ${_out})
  endif()
  ExternalProject_Add(part_${_p}
    SOURCE_DIR ${_src_${_p}}
    BINARY_DIR ${_bin}
    LIST_SEPARATOR "|"
    CMAKE_ARGS ${_common} ${_flags_${_p}} -DSPEEDY_ONE_PART=${_p}
    BUILD_COMMAND ${CMAKE_COMMAND} --build ${_bin} --target ${_tgt_${_p}} ${_jobs}
    ${_drop}
    INSTALL_COMMAND ""
    BUILD_ALWAYS ON
    BUILD_BYPRODUCTS ${_out} ${_out}.link
    USES_TERMINAL_BUILD ON
    DEPENDS ${_prev})   # one part at a time: each build is parallel inside
  set(_prev part_${_p})
  list(APPEND _part_targets part_${_p})
  list(APPEND _part_files ${_out})
endforeach()

execute_process(COMMAND git -C ${_root} rev-parse HEAD OUTPUT_VARIABLE _rev OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
if(NOT _rev)
  set(_rev unknown)
endif()
add_library(speedy_one_main OBJECT ${_root}/src/program/one_main.cpp)
target_include_directories(speedy_one_main PRIVATE ${_root}/src/fastcore/include)
target_compile_definitions(speedy_one_main PRIVATE SPEEDY_ONE_REVISION="${_rev}" $<$<NOT:$<BOOL:${_new_parts}>>:SPEEDY_ONE_NO_NEW_PARTS>)

find_program(SPEEDY_OBJCOPY NAMES objcopy REQUIRED)
get_filename_component(_cuda_bin "${CMAKE_CUDA_COMPILER}" DIRECTORY)
find_program(SPEEDY_CUOBJDUMP NAMES cuobjdump HINTS ${_cuda_bin} $ENV{CUDA_PATH}/bin /usr/local/cuda/bin)
# the link checks with it that each part has kernels for every card type asked for; one card type can be built without the check
set(_check_archs --cuobjdump ${SPEEDY_CUOBJDUMP} --archs "${_archs}")
if(NOT SPEEDY_CUOBJDUMP)
  if(_archs MATCHES "[|]")
    message(FATAL_ERROR "cuobjdump (CUDA toolkit) is needed to check a build for several card types: set -DSPEEDY_CUOBJDUMP=PATH")
  endif()
  message(WARNING "no cuobjdump: the program's card types are not checked")
  set(_check_archs)
endif()
# no part's static initializers run at the start (CUDA module registrations: glm53's kernels alone are 86 MB), only the
# picked part's: with the engines' CUDA_MODULE_LOADING=EAGER every registered module is loaded into every GPU context
set(_lazy)
foreach(_p IN LISTS _parts)
  list(APPEND _lazy --lazy-init part-${_p}/${_file_${_p}}.part.o=${_p})
endforeach()
add_custom_command(OUTPUT ${CMAKE_BINARY_DIR}/speedy
  COMMAND ${Python3_EXECUTABLE} ${_root}/tools/one/final_link.py --cxx ${CMAKE_CXX_COMPILER} --out ${CMAKE_BINARY_DIR}/speedy
          --objcopy ${SPEEDY_OBJCOPY} ${_lazy} ${_check_archs}
          --alias speedy-inkling --alias ${SPEEDY_OLD_NAME} --alias ${SPEEDY_OLD_NAME}-inkling $<TARGET_OBJECTS:speedy_one_main> -- ${_part_files}
  DEPENDS speedy_one_main $<TARGET_OBJECTS:speedy_one_main> ${_part_files} ${_part_targets}
          ${_root}/tools/one/final_link.py
  COMMAND_EXPAND_LISTS VERBATIM
  COMMENT "Linking the one-engine speedy (${_parts})")
add_custom_target(speedy_one ALL DEPENDS ${CMAKE_BINARY_DIR}/speedy)

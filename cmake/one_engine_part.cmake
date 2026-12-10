# One-engine build (engines/one/CMakeLists.txt): `-DSTRATA_ONE_PART=<name>` turns an engine program into a PART of the
# multi-engine `strata` instead of an executable.  The program's main() is compiled as `strata_entry_<name>` (extern "C",
# STRATA_ENTRY) and its link step is replaced (linker launcher tools/one/part_link.py) by a relocatable link of the
# program's own objects and static libraries into `<output>.part.o`, in which every symbol but the entry is made local.
# Each part keeps the kernels and constants it was compiled with (its own STRATA_SHAPE), so two shapes of the same sources
# live in one executable without clashing.  The shared libraries and system flags the program links with are written
# beside it (`<output>.part.o.link`) for the final link.  Not set: nothing here changes the build.
set(STRATA_ONE_PART "" CACHE STRING "Internal (engines/one): build the engine program as the one-engine part <name>")
function(strata_one_part target)
  if(NOT STRATA_ONE_PART)
    return()
  endif()
  if(WIN32 OR APPLE)
    message(FATAL_ERROR "STRATA_ONE_PART: the one-engine build needs GNU ld (-r) and objcopy (Linux)")
  endif()
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  find_program(STRATA_OBJCOPY NAMES objcopy REQUIRED)
  set(_entry "strata_entry_${STRATA_ONE_PART}")
  # the entry name for the file that holds main() only (the other sources do not mention it)
  target_compile_definitions(${target} PRIVATE STRATA_ENTRY=${_entry})
  set(_launcher ${Python3_EXECUTABLE} ${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../tools/one/part_link.py --entry ${_entry}
                --objcopy ${STRATA_OBJCOPY} --)
  set_target_properties(${target} PROPERTIES CXX_LINKER_LAUNCHER "${_launcher}" CUDA_LINKER_LAUNCHER "${_launcher}"
                                             C_LINKER_LAUNCHER "${_launcher}" SUFFIX ".part.o")
  message(STATUS "Strata: ${target} is the one-engine part '${STRATA_ONE_PART}' (entry ${_entry})")
endfunction()

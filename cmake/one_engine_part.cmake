# One-engine build (engines/one/CMakeLists.txt): `-DSPEEDY_ONE_PART=<name>` turns an engine program into a PART of the
# multi-engine `speedy` instead of an executable.  The program's main() is compiled as `speedy_entry_<name>` (extern "C",
# SPEEDY_ENTRY) and its link step is replaced (linker launcher tools/one/part_link.py) by a relocatable link of the
# program's own objects and static libraries into `<output>.part.o`, in which every symbol but the entry is made local.
# Each part keeps the kernels and constants it was compiled with (its own SPEEDY_SHAPE), so two shapes of the same sources
# live in one executable without clashing.  The shared libraries and system flags the program links with are written
# beside it (`<output>.part.o.link`) for the final link.  Not set: nothing here changes the build.
set(SPEEDY_ONE_PART "" CACHE STRING "Internal (engines/one): build the engine program as the one-engine part <name>")
function(speedy_one_part target)
  if(NOT SPEEDY_ONE_PART)
    return()
  endif()
  if(WIN32 OR APPLE)
    message(FATAL_ERROR "SPEEDY_ONE_PART: the one-engine build needs GNU ld (-r) and objcopy (Linux)")
  endif()
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  find_program(SPEEDY_OBJCOPY NAMES objcopy REQUIRED)
  set(_entry "speedy_entry_${SPEEDY_ONE_PART}")
  # the entry name for the file that holds main() only (the other sources do not mention it)
  target_compile_definitions(${target} PRIVATE SPEEDY_ENTRY=${_entry})
  set(_launcher ${Python3_EXECUTABLE} ${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../tools/one/part_link.py --entry ${_entry}
                --objcopy ${SPEEDY_OBJCOPY} --)
  set_target_properties(${target} PROPERTIES CXX_LINKER_LAUNCHER "${_launcher}" CUDA_LINKER_LAUNCHER "${_launcher}"
                                             C_LINKER_LAUNCHER "${_launcher}" SUFFIX ".part.o")
  message(STATUS "Speedy: ${target} is the one-engine part '${SPEEDY_ONE_PART}' (entry ${_entry})")
endfunction()

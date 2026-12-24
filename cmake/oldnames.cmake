# cmake/oldnames.cmake - a build folder configured by an earlier version keeps its choices.
#
# Until 0.8 every option of this project started with the earlier name's prefix (-D<OLD>_ENABLE_CUDA=ON ...).  A build
# folder made then still has them in its CMakeCache.txt, and the updaters of 0.6 - 0.7 rebuild in that folder without
# configuring anew.  Included before the options are declared: each cached old-prefix value becomes the SPEEDY_ one
# unless that is set already (SPEEDY_ wins), so the rebuilt engine has the same backend and kernels as before.
# The old word is never written in one piece, so tools/dev/rename.py leaves this file alone.
set(SPEEDY_OLD_NAME "str")
string(APPEND SPEEDY_OLD_NAME "ata")
string(TOUPPER "${SPEEDY_OLD_NAME}" _speedy_old_prefix)
get_cmake_property(_speedy_cache_vars CACHE_VARIABLES)
foreach(_v IN LISTS _speedy_cache_vars)
  if(_v MATCHES "^${_speedy_old_prefix}_(.+)$")
    set(_new "SPEEDY_${CMAKE_MATCH_1}")
    if(NOT DEFINED CACHE{${_new}})
      get_property(_type CACHE ${_v} PROPERTY TYPE)
      if(NOT _type MATCHES "^(BOOL|PATH|FILEPATH|STRING)$")
        set(_type STRING)
      endif()
      set(${_new} "${${_v}}" CACHE ${_type} "taken over from ${_v} of this build folder")
      message(STATUS "${_new}=${${_v}} (from ${_v} of this build folder)")
    endif()
  endif()
endforeach()

# speedy_old_program_name(<target> [<file name>]): the program also answers to its earlier file name (a link beside it;
# on Windows a copy).  `cmake --build <dir> --target <old name>` builds the new program, as the 0.6 - 0.7 updaters ask.
function(speedy_old_program_name target)
  set(_file ${ARGV1})
  if(NOT _file)
    set(_file ${target})
  endif()
  string(REGEX REPLACE "^speedy" "${SPEEDY_OLD_NAME}" _old "${_file}")
  if(_old STREQUAL _file OR TARGET ${_old} OR NOT TARGET ${target})
    return()
  endif()
  if(WIN32)
    add_custom_target(${_old} ALL DEPENDS ${target}
      COMMAND ${CMAKE_COMMAND} -E copy_if_different $<TARGET_FILE:${target}> $<TARGET_FILE_DIR:${target}>/${_old}.exe VERBATIM)
  else()
    add_custom_target(${_old} ALL DEPENDS ${target}
      COMMAND ${CMAKE_COMMAND} -E create_symlink ${_file} $<TARGET_FILE_DIR:${target}>/${_old} VERBATIM)
  endif()
endfunction()

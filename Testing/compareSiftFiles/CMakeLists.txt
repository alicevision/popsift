if(NOT CMAKE_SOURCE_DIR STREQUAL PROJECT_SOURCE_DIR)
  # I am top-level project, i.e. I am not being include by another project
  cmake_minimum_required(VERSION 3.24) # same as PopSift
  project(PopSiftCompareDescriptors LANGUAGES CXX)

  include(GNUInstallDirs)

  set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}/${CMAKE_SYSTEM_NAME}-${CMAKE_SYSTEM_PROCESSOR}")
  set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}/${CMAKE_SYSTEM_NAME}-${CMAKE_SYSTEM_PROCESSOR}")
else()
  # I am a debugging tool, don't debug me
  set(CMAKE_BUILD_TYPE Release)
endif()

if(PopSift_BOOST_USE_STATIC_LIBS)
  set(Boost_USE_STATIC_LIBS ON)
endif()
if(CMAKE_VERSION VERSION_GREATER_EQUAL "3.30")
  # Prefer Boost's own cmake config.
  cmake_policy(SET CMP0167 NEW)
endif()
find_package(Boost 1.71.0 REQUIRED COMPONENTS program_options)
if(WIN32)
  add_definitions("-DBOOST_ALL_NO_LIB")
endif(WIN32)

#############################################################
# compareSiftFiles
#############################################################

add_executable(popsift-compareSiftFiles
               compareSiftFiles.cpp
               csf_feat.cpp csf_feat.h
               csf_match.cpp csf_match.h
	       csf_options.cpp csf_options.h)

target_include_directories(popsift-compareSiftFiles PUBLIC ${Boost_INCLUDE_DIRS})
target_link_libraries(popsift-compareSiftFiles PUBLIC ${Boost_LIBRARIES})

include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/CheckParallelExecution.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/CheckStdFormat.cmake)

# C++17 for <execution>, C++20 for std::format if available
set_target_properties(popsift-compareSiftFiles PROPERTIES
                      CXX_STANDARD ${Csf_CXX_STANDARD}
                      CXX_STANDARD_REQUIRED ON)
if(NOT Csf_HAVE_STD_FORMAT)
  target_link_libraries(popsift-compareSiftFiles PRIVATE fmt::fmt)
endif()

configure_file(${CMAKE_CURRENT_SOURCE_DIR}/cmake/csf_config.h.in
               ${CMAKE_CURRENT_BINARY_DIR}/csf_config.h @ONLY)
target_include_directories(popsift-compareSiftFiles PRIVATE ${CMAKE_CURRENT_BINARY_DIR})

# cmake/CheckParallelExecution.cmake has found TBB if libstdc++ needs it
# for the parallel algorithms.
if(Csf_HAVE_PAR_EXECUTION AND TBB_FOUND)
  target_link_libraries(popsift-compareSiftFiles PRIVATE TBB::tbb)
endif()

# SIMDification of small loops with gcc works with -O3 -march=native -ftree-vectorize
# How to make sure this happens?

#############################################################
# unit tests, run by ctest
#############################################################

if(PopSift_BUILD_TESTING)
  find_package(Python3 3.8 COMPONENTS Interpreter)
  if(Python3_Interpreter_FOUND)
    foreach(_case IN ITEMS agreement best-at-position identical shifted missing empty
                           orientation-wrap same-position max-avg-dist)
      add_test(NAME compareSiftFiles/${_case}
               COMMAND "${Python3_EXECUTABLE}"
                       "${CMAKE_CURRENT_SOURCE_DIR}/test_compare_sift_files.py"
                       --tool "$<TARGET_FILE:popsift-compareSiftFiles>"
                       --work-dir "${CMAKE_CURRENT_BINARY_DIR}/unit"
                       ${_case})
      set_tests_properties(compareSiftFiles/${_case} PROPERTIES
                           LABELS "cpu;unit")
    endforeach()
  else()
    message(STATUS "No Python 3.8 or newer: no unit tests of popsift-compareSiftFiles")
  endif()
endif()

#############################################################
# installation
#############################################################

install(TARGETS popsift-compareSiftFiles DESTINATION ${CMAKE_INSTALL_BINDIR})

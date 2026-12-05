cmake_minimum_required(VERSION 3.20)
project(subsweep VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

add_library(subsweep STATIC)
add_library(subsweep::subsweep ALIAS subsweep)
set_target_properties(subsweep PROPERTIES POSITION_INDEPENDENT_CODE ON)

target_include_directories(subsweep
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)

# Numerics supplies the linear algebra used by the subsweep algorithms.
include(FetchContent)
set(SUBSWEEP_NUMERICS_DIR "${CMAKE_CURRENT_SOURCE_DIR}/ext/numerics"
    CACHE PATH "numerics source tree")
if(NOT EXISTS "${SUBSWEEP_NUMERICS_DIR}/CMakeLists.txt")
  message(FATAL_ERROR "numerics was not found at ${SUBSWEEP_NUMERICS_DIR}. "
                      "Run `git submodule update --init ext/numerics`, or set SUBSWEEP_NUMERICS_DIR.")
endif()
FetchContent_Declare(numerics SOURCE_DIR "${SUBSWEEP_NUMERICS_DIR}")
FetchContent_MakeAvailable(numerics)
target_link_libraries(subsweep PUBLIC numerics::numerics)
include(cmake/klu.cmake)

include(CTest)
option(SUBSWEEP_BUILD_BENCHMARKS "Build the benchmarks" OFF)
option(SUBSWEEP_BUILD_EXAMPLES "Build the small user examples" OFF)
option(SUBSWEEP_BUILD_VALIDATION "Build the statistical validation programs" OFF)
option(SUBSWEEP_BUILD_DOCS "Build the documentation site with mkdocs" OFF)

if(SUBSWEEP_BUILD_BENCHMARKS OR (BUILD_TESTING AND SUBSWEEP_BUILD_VALIDATION))
  include(cmake/json.cmake)
endif()

if(BUILD_TESTING)
  add_subdirectory(tests)
endif()

if(SUBSWEEP_BUILD_BENCHMARKS)
  add_subdirectory(benchmarks)
endif()

if(SUBSWEEP_BUILD_EXAMPLES)
  add_subdirectory(examples)
endif()

if(SUBSWEEP_BUILD_DOCS)
  add_subdirectory(docs)
endif()

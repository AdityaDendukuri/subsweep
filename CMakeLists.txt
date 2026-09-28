cmake_minimum_required(VERSION 3.20)
project(subsweep VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

add_library(subsweep INTERFACE)
add_library(subsweep::subsweep ALIAS subsweep)

target_include_directories(subsweep
  INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)

# Numerics supplies the linear algebra used by the subsweep algorithms.
include(FetchContent)
set(SUBSWEEP_NUMERICS_DIR "${CMAKE_CURRENT_SOURCE_DIR}/ext/numerics"
    CACHE PATH "numerics source tree; the ext/numerics submodule by default")
if(NOT EXISTS "${SUBSWEEP_NUMERICS_DIR}/CMakeLists.txt")
  message(FATAL_ERROR "numerics was not found at ${SUBSWEEP_NUMERICS_DIR}. "
                      "Run `git submodule update --init`, or set SUBSWEEP_NUMERICS_DIR.")
endif()
FetchContent_Declare(numerics SOURCE_DIR "${SUBSWEEP_NUMERICS_DIR}")
FetchContent_MakeAvailable(numerics)
target_link_libraries(subsweep INTERFACE numerics::numerics)

include(CTest)
option(SUBSWEEP_BUILD_BENCHMARKS "Build the benchmarks" OFF)
option(SUBSWEEP_BUILD_EXAMPLES "Build the small user examples" OFF)
option(SUBSWEEP_BUILD_PAPER_FIGS "Build the manuscript figure programs" OFF)

if(BUILD_TESTING)
  add_subdirectory(tests)
endif()

if(SUBSWEEP_BUILD_BENCHMARKS)
  add_subdirectory(benchmarks)
endif()

if(SUBSWEEP_BUILD_EXAMPLES OR SUBSWEEP_BUILD_PAPER_FIGS)
  find_package(OpenMP)
  add_subdirectory(examples)
endif()

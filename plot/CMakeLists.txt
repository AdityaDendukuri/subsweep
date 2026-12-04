cmake_minimum_required(VERSION 3.20)
project(subsweep_plots LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

include(FetchContent)
set(NUMERICS_DIR "${CMAKE_CURRENT_LIST_DIR}/../ext/numerics" CACHE PATH "numerics source tree")
FetchContent_Declare(numerics SOURCE_DIR "${NUMERICS_DIR}")
FetchContent_MakeAvailable(numerics)
add_subdirectory(../ext/json "${CMAKE_CURRENT_BINARY_DIR}/json")

foreach(name michaelis_menten oregonator committor factor_sampling)
  add_executable(${name} ${name}.cpp)
  target_link_libraries(${name} PRIVATE subsweep::io numerics::plot)
endforeach()

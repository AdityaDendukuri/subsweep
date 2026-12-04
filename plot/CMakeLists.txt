cmake_minimum_required(VERSION 3.20)
project(subsweep_plots LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_subdirectory(.. "${CMAKE_CURRENT_BINARY_DIR}/subsweep" EXCLUDE_FROM_ALL)

set(SUBSWEEP_PLOT_SOURCES "${CMAKE_CURRENT_LIST_DIR}/../src/io/plot")

add_executable(talbot_vs_fsp_laplacian "${SUBSWEEP_PLOT_SOURCES}/talbot_vs_fsp_laplacian.cpp")
target_link_libraries(talbot_vs_fsp_laplacian PRIVATE subsweep numerics::plot)

add_executable(toggle_switch "${SUBSWEEP_PLOT_SOURCES}/toggle_switch.cpp")
target_link_libraries(toggle_switch PRIVATE subsweep numerics::plot)
target_include_directories(toggle_switch PRIVATE ../examples)

if(NOT TARGET subsweep::io)
  include(../cmake/json.cmake)
endif()
add_executable(phage_lambda "${SUBSWEEP_PLOT_SOURCES}/phage_lambda.cpp")
target_link_libraries(phage_lambda PRIVATE subsweep subsweep::io numerics::plot)

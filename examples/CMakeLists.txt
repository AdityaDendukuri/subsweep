# Small examples show the public operations in a user-written sweep loop.
function(subsweep_example name)
  add_executable(${name} ${name}.cpp)
  target_link_libraries(${name} PRIVATE subsweep ${ARGN})
  target_include_directories(${name} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
endfunction()

subsweep_example(oregonator_walkers)
subsweep_example(oregonator_trajectory)
subsweep_example(oregonator_population)
subsweep_example(grid_drift)

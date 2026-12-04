# Small examples show the public operations in a user-written sweep loop.
function(subsweep_example source)
  get_filename_component(name "${source}" NAME_WE)
  add_executable(${name} ${source})
  target_link_libraries(${name} PRIVATE subsweep ${ARGN})
  target_include_directories(${name} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
endfunction()

subsweep_example(cme/oregonator_walkers.cpp)
subsweep_example(cme/oregonator_trajectory.cpp)
subsweep_example(cme/oregonator_population.cpp)
subsweep_example(grid_drift.cpp)

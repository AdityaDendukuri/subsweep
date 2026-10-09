# Small examples show the public operations in a user-written sweep loop.
function(subsweep_example name)
  add_executable(${name} ${name}.cpp)
  target_link_libraries(${name} PRIVATE subsweep numerics::plot ${ARGN})
  target_include_directories(${name} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
endfunction()

subsweep_example(oregonator_walkers)
subsweep_example(oregonator_trajectory)
subsweep_example(oregonator_population)
subsweep_example(grid_drift)

# Figure generation keeps experiment settings, ensemble bookkeeping, and
# plotting code separate from the examples of the library API.
if(SUBSWEEP_BUILD_PAPER_FIGS)
  function(subsweep_paper_figure name)
    add_executable(${name} paper_figs/${name}.cpp)
    target_link_libraries(${name} PRIVATE subsweep numerics::plot ${ARGN})
    target_include_directories(${name} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
  endfunction()

  subsweep_paper_figure(oregonator_mean_time OpenMP::OpenMP_CXX)
  subsweep_paper_figure(toggle_switch)
  subsweep_paper_figure(michaelis_menten)
  subsweep_paper_figure(density_laplacian numerics::io OpenMP::OpenMP_CXX)
  subsweep_paper_figure(laplacian_trajectories numerics::io OpenMP::OpenMP_CXX)
  subsweep_paper_figure(talbot_vs_fsp_laplacian numerics::io)
endif()

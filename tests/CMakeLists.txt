# Assertions live in check.hpp rather than <cassert>: this project builds
# Release by default, so `assert` is compiled out.
function(subsweep_test name)
  add_executable(${name} ${name}.cpp)
  target_link_libraries(${name} PRIVATE subsweep)
  target_include_directories(${name} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
  add_test(NAME ${name} COMMAND ${name})
endfunction()

subsweep_test(test_subnetwork)
subsweep_test(test_operations)
subsweep_test(test_factor_sampling)
subsweep_test(test_laplace)
subsweep_test(test_sweeps)
subsweep_test(test_selection)

if(SUBSWEEP_BUILD_VALIDATION)
  add_subdirectory(validation)
endif()

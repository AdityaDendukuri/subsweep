# Wall time and efficiency of the three regimes against the capacity.
add_executable(regime_scaling regime_scaling.cpp)
target_link_libraries(regime_scaling PRIVATE subsweep numerics::plot)
target_include_directories(regime_scaling PRIVATE ${CMAKE_SOURCE_DIR}/examples)

add_executable(factor_sampling factor_sampling.cpp)
target_link_libraries(factor_sampling PRIVATE subsweep)

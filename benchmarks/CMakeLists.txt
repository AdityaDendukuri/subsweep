# Wall time and efficiency of the three regimes against the capacity.
add_executable(regime_scaling regime_scaling.cpp)
target_link_libraries(regime_scaling PRIVATE subsweep numerics::plot)
target_include_directories(regime_scaling PRIVATE ${CMAKE_SOURCE_DIR}/examples)

add_executable(computational_scaling computational_scaling.cpp)
target_link_libraries(computational_scaling PRIVATE subsweep)
target_include_directories(computational_scaling PRIVATE ${CMAKE_SOURCE_DIR}/examples)

add_executable(block_law_reuse block_law_reuse.cpp)
target_link_libraries(block_law_reuse PRIVATE subsweep)

add_executable(factor_sampling factor_sampling.cpp)
target_link_libraries(factor_sampling PRIVATE subsweep numerics::plot)
target_include_directories(factor_sampling PRIVATE ${CMAKE_SOURCE_DIR}/examples)

add_executable(factor_laplace factor_laplace.cpp)
target_link_libraries(factor_laplace PRIVATE subsweep)

add_executable(factor_work factor_work.cpp)
target_link_libraries(factor_work PRIVATE subsweep)
target_include_directories(factor_work PRIVATE ${CMAKE_SOURCE_DIR}/examples)

add_executable(factor_time_test factor_time_test.cpp)
target_link_libraries(factor_time_test PRIVATE subsweep)

add_executable(cut_time_scaling cut_time_scaling.cpp)
target_link_libraries(cut_time_scaling PRIVATE subsweep numerics::plot)

add_executable(stiff_enzyme_scaling stiff_enzyme_scaling.cpp)
target_link_libraries(stiff_enzyme_scaling PRIVATE subsweep numerics::plot)
target_include_directories(stiff_enzyme_scaling PRIVATE ${CMAKE_SOURCE_DIR}/examples)

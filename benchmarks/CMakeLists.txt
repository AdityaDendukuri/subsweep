add_executable(regime_scaling regime_scaling.cpp)
target_link_libraries(regime_scaling PRIVATE subsweep numerics::io)
target_include_directories(regime_scaling PRIVATE ${CMAKE_SOURCE_DIR}/examples)

add_executable(computational_scaling computational_scaling.cpp)
target_link_libraries(computational_scaling PRIVATE subsweep numerics::io)
target_include_directories(computational_scaling PRIVATE ${CMAKE_SOURCE_DIR}/examples)

add_executable(factor_sampling factor_sampling.cpp)
target_link_libraries(factor_sampling PRIVATE subsweep numerics::io numerics::openmp)
target_include_directories(factor_sampling PRIVATE ${CMAKE_SOURCE_DIR}/examples)

add_executable(factor_laplace_crossover factor_laplace_crossover.cpp)
target_link_libraries(factor_laplace_crossover PRIVATE subsweep numerics::io)
target_include_directories(factor_laplace_crossover PRIVATE ${CMAKE_SOURCE_DIR}/examples)

add_executable(factor_work factor_work.cpp)
target_link_libraries(factor_work PRIVATE subsweep)
target_include_directories(factor_work PRIVATE ${CMAKE_SOURCE_DIR}/examples)

add_executable(factor_time_test factor_time_test.cpp)
target_link_libraries(factor_time_test PRIVATE subsweep)

add_executable(cut_time_scaling cut_time_scaling.cpp)
target_link_libraries(cut_time_scaling PRIVATE subsweep numerics::io numerics::openmp)
target_include_directories(cut_time_scaling PRIVATE ${CMAKE_SOURCE_DIR}/examples)

add_executable(stiff_enzyme_scaling stiff_enzyme_scaling.cpp)
target_link_libraries(stiff_enzyme_scaling PRIVATE subsweep numerics::io)
target_include_directories(stiff_enzyme_scaling PRIVATE ${CMAKE_SOURCE_DIR}/examples)

add_executable(michaelis_menten_population_scaling michaelis_menten_population_scaling.cpp)
target_link_libraries(michaelis_menten_population_scaling PRIVATE subsweep numerics::io)
target_include_directories(michaelis_menten_population_scaling PRIVATE ${CMAKE_SOURCE_DIR}/examples)

if(NUMERICS_HAS_KLU)
  add_executable(numerical_parallelism numerical_parallelism.cpp)
  target_link_libraries(numerical_parallelism PRIVATE subsweep numerics::io numerics::openmp)
  target_include_directories(numerical_parallelism PRIVATE ${CMAKE_SOURCE_DIR}/examples)
endif()

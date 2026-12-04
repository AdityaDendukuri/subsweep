set(SUBSWEEP_EXAMPLES_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../examples")

add_executable(factorization_scaling factorization_scaling.cpp)
target_link_libraries(factorization_scaling PRIVATE subsweep subsweep::io numerics::openmp)
target_include_directories(factorization_scaling PRIVATE ${SUBSWEEP_EXAMPLES_DIR})

add_executable(computational_scaling computational_scaling.cpp)
target_link_libraries(computational_scaling PRIVATE subsweep)
target_include_directories(computational_scaling PRIVATE ${SUBSWEEP_EXAMPLES_DIR})

add_executable(factor_sampling factor_sampling.cpp)
target_link_libraries(factor_sampling PRIVATE subsweep subsweep::io numerics::openmp)
target_include_directories(factor_sampling PRIVATE ${SUBSWEEP_EXAMPLES_DIR})

add_executable(resolvent_sampling resolvent_sampling.cpp)
target_link_libraries(resolvent_sampling PRIVATE subsweep subsweep::io numerics::openmp)
target_include_directories(resolvent_sampling PRIVATE ${SUBSWEEP_EXAMPLES_DIR})

add_executable(cut_time_scaling cut_time_scaling.cpp)
target_link_libraries(cut_time_scaling PRIVATE subsweep subsweep::io numerics::openmp)
target_include_directories(cut_time_scaling PRIVATE ${SUBSWEEP_EXAMPLES_DIR})

add_executable(enzyme_rate_scaling enzyme_rate_scaling.cpp)
target_link_libraries(enzyme_rate_scaling PRIVATE subsweep subsweep::io numerics::openmp)
target_include_directories(enzyme_rate_scaling PRIVATE ${SUBSWEEP_EXAMPLES_DIR})

add_executable(michaelis_menten_population_scaling michaelis_menten_population_scaling.cpp)
target_link_libraries(michaelis_menten_population_scaling PRIVATE subsweep subsweep::io numerics::openmp)
target_include_directories(michaelis_menten_population_scaling PRIVATE ${SUBSWEEP_EXAMPLES_DIR})

add_executable(block_distr_reuse block_distr_reuse.cpp)
target_link_libraries(block_distr_reuse PRIVATE subsweep)

add_executable(committor_laplace committor_laplace.cpp)
target_link_libraries(committor_laplace PRIVATE subsweep subsweep::io numerics::openmp)
target_include_directories(committor_laplace PRIVATE ${SUBSWEEP_EXAMPLES_DIR})

add_executable(phage_lambda_efficiency phage_lambda_efficiency.cpp)
target_link_libraries(phage_lambda_efficiency PRIVATE subsweep subsweep::io numerics::openmp)
target_include_directories(phage_lambda_efficiency PRIVATE ${SUBSWEEP_EXAMPLES_DIR})

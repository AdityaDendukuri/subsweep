function(subsweep_validation name)
  set(subsweep_source_dir "${CMAKE_CURRENT_SOURCE_DIR}/../..")
  add_executable(validate_${name} ${name}.cpp)
  target_link_libraries(validate_${name} PRIVATE subsweep subsweep::io ${ARGN})
  target_include_directories(validate_${name} PRIVATE ${subsweep_source_dir}
                                                        ${subsweep_source_dir}/examples)
  add_test(NAME validate_${name} COMMAND validate_${name})
  set_tests_properties(validate_${name} PROPERTIES WORKING_DIRECTORY ${subsweep_source_dir})
endfunction()

subsweep_validation(michaelis_menten)
subsweep_validation(oregonator numerics::openmp)
subsweep_validation(committor numerics::openmp)

# Run the supplementary validations explicitly with the published settings.
foreach(name IN ITEMS acme_mapk phage_lambda)
  add_executable(validate_${name} ${name}.cpp)
  target_link_libraries(validate_${name} PRIVATE subsweep subsweep::io numerics::openmp)
  target_include_directories(validate_${name} PRIVATE ../../examples)
endforeach()

# The documentation site. The Python packages in requirements.txt are installed into a
# private virtual environment in the build directory on the first docs build.
find_package(Python3 REQUIRED COMPONENTS Interpreter)

set(_docs_venv ${CMAKE_CURRENT_BINARY_DIR}/venv)
if(WIN32)
  set(_docs_python ${_docs_venv}/Scripts/python.exe)
else()
  set(_docs_python ${_docs_venv}/bin/python)
endif()
set(_docs_requirements ${CMAKE_CURRENT_SOURCE_DIR}/requirements.txt)
set(_docs_env_stamp ${_docs_venv}/requirements.stamp)

add_custom_command(
  OUTPUT ${_docs_env_stamp}
  COMMAND ${Python3_EXECUTABLE} -m venv ${_docs_venv}
  COMMAND ${_docs_python} -m pip install --quiet --disable-pip-version-check
          -r ${_docs_requirements}
  COMMAND ${CMAKE_COMMAND} -E touch ${_docs_env_stamp}
  DEPENDS ${_docs_requirements}
  COMMENT "Setting up the documentation Python environment"
  VERBATIM)

add_custom_target(docs
  COMMAND ${_docs_python} -m mkdocs build --strict
          --config-file ${CMAKE_SOURCE_DIR}/mkdocs.yml
          --site-dir ${CMAKE_CURRENT_BINARY_DIR}/site
  COMMAND ${CMAKE_COMMAND} -E touch ${CMAKE_CURRENT_BINARY_DIR}/site/.nojekyll
  DEPENDS ${_docs_env_stamp}
  WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
  COMMENT "Building the documentation site"
  VERBATIM)

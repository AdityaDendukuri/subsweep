find_package(nlohmann_json CONFIG QUIET)
if(NOT TARGET nlohmann_json::nlohmann_json)
  include(FetchContent)
  if(POLICY CMP0135)
    cmake_policy(SET CMP0135 NEW)
  endif()
  FetchContent_Declare(nlohmann_json
    URL https://github.com/nlohmann/json/releases/download/v3.11.3/json.tar.xz
    URL_HASH SHA256=d6c65aca6b1ed68e7a182f4757257b107ae403032760ed6ef121c9d55e81757d)
  FetchContent_MakeAvailable(nlohmann_json)
endif()

add_library(subsweep_io INTERFACE)
add_library(subsweep::io ALIAS subsweep_io)
target_include_directories(subsweep_io INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(subsweep_io INTERFACE nlohmann_json::nlohmann_json)

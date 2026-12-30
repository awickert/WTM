# hierarchy_export.x, built by itself and outside the model's build (the model's CMakeLists.txt is not changed).
# On Agate:  source scripts/msi_env.sh; cmake -S benchmark/region_partition -B build-region; cmake --build build-region
cmake_minimum_required(VERSION 3.9)
project(region_partition LANGUAGES CXX)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()
set(USE_GDAL ON)
set(RICHDEM_NO_PROGRESS ON CACHE BOOL "" FORCE)
find_package(GDAL REQUIRED)
find_package(OpenMP)
set(WITH_TESTS OFF)   # RichDEM's own unit tests are its own to run
set(CMAKE_DISABLE_FIND_PACKAGE_Boost ON)   # RichDEM without Boost.Serialization, as in the model's build
add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/../../common/richdem ${CMAKE_BINARY_DIR}/richdem EXCLUDE_FROM_ALL)
# The depression hierarchy, for its headers (the target `dephier`), with the richdem above: as the model takes it.
add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/../../common/dephier ${CMAKE_BINARY_DIR}/dephier EXCLUDE_FROM_ALL)
add_executable(hierarchy_export.x hierarchy_export.cpp ${CMAKE_CURRENT_SOURCE_DIR}/../../src/update_effective_storativity.cpp)
target_compile_options(hierarchy_export.x PRIVATE -O3 -Wall -Wextra -pedantic)
target_link_libraries(hierarchy_export.x PRIVATE dephier richdem)
target_compile_features(hierarchy_export.x PRIVATE cxx_std_20)
add_executable(watershed_of_outlet.x watershed_of_outlet.cpp ${CMAKE_CURRENT_SOURCE_DIR}/../../src/update_effective_storativity.cpp)
target_compile_options(watershed_of_outlet.x PRIVATE -O3 -Wall -Wextra -pedantic)
target_link_libraries(watershed_of_outlet.x PRIVATE dephier richdem)
target_compile_features(watershed_of_outlet.x PRIVATE cxx_std_20)

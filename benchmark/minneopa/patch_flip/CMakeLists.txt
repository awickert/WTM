# patch_hierarchy.x, built by itself as benchmark/region_partition's tools are.
# On Agate:  source scripts/msi_env.sh; cmake -S benchmark/minneopa/patch_flip -B build-patch; cmake --build build-patch
cmake_minimum_required(VERSION 3.9)
project(patch_flip LANGUAGES CXX)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()
set(USE_GDAL ON)
set(RICHDEM_NO_PROGRESS ON CACHE BOOL "" FORCE)
find_package(GDAL REQUIRED)
find_package(OpenMP)
set(WITH_TESTS OFF)   # RichDEM's own unit tests are its own to run
set(CMAKE_DISABLE_FIND_PACKAGE_Boost ON)   # RichDEM without Boost.Serialization, as in the model's build
add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/../../../common/richdem ${CMAKE_BINARY_DIR}/richdem EXCLUDE_FROM_ALL)
# The depression hierarchy, for its headers (the target `dephier`), with the richdem above: as the model takes it.
add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/../../../common/dephier ${CMAKE_BINARY_DIR}/dephier EXCLUDE_FROM_ALL)
add_executable(patch_hierarchy.x patch_hierarchy.cpp ${CMAKE_CURRENT_SOURCE_DIR}/../../../src/update_effective_storativity.cpp)
target_compile_options(patch_hierarchy.x PRIVATE -O3 -Wall -Wextra -pedantic)
target_link_libraries(patch_hierarchy.x PRIVATE dephier richdem)
target_compile_features(patch_hierarchy.x PRIVATE cxx_std_20)
# dh_dump.x: the whole hierarchy of a study area, written out, to hold two builds of WTM against each other
add_executable(dh_dump.x dh_dump.cpp ${CMAKE_CURRENT_SOURCE_DIR}/../../../src/update_effective_storativity.cpp)
target_compile_options(dh_dump.x PRIVATE -O3 -Wall -Wextra -pedantic)
target_link_libraries(dh_dump.x PRIVATE dephier richdem)
target_compile_features(dh_dump.x PRIVATE cxx_std_20)
# raster_dump.x: model: sequentially_coupled's hierarchy of a raster, written out as dh_dump.x writes a network's
add_executable(raster_dump.x raster_dump.cpp ${CMAKE_CURRENT_SOURCE_DIR}/../../../src/update_effective_storativity.cpp)
target_compile_options(raster_dump.x PRIVATE -O3 -Wall -Wextra -pedantic)
target_link_libraries(raster_dump.x PRIVATE dephier richdem)
target_compile_features(raster_dump.x PRIVATE cxx_std_20)

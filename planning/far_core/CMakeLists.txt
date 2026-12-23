# far_core: C++ core of the FAR planner, built as a pybind11 extension module.
# Build:  cmake -B build && cmake --build build -j
# Output: build/far_core*.so (added to sys.path by far_backend.py; no install step needed).
cmake_minimum_required(VERSION 3.14)
project(far_core CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# Default to an optimized build. Without this, CMake compiles with no optimization flags.
# No -march=native / -ffast-math: results must stay bit-identical to the Python reference.
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

find_package(Python COMPONENTS Interpreter Development REQUIRED)
find_package(pybind11 CONFIG QUIET)
if(NOT pybind11_FOUND)
  execute_process(COMMAND python3 -m pybind11 --cmakedir OUTPUT_VARIABLE PYB_DIR OUTPUT_STRIP_TRAILING_WHITESPACE)
  if(PYB_DIR)
    find_package(pybind11 CONFIG REQUIRED HINTS ${PYB_DIR})
  endif()
endif()
find_package(pybind11 CONFIG REQUIRED)

pybind11_add_module(far_core
  src/far_core.cpp
  src/voxel_core.cpp
  src/frontier_core.cpp
  src/raycast_core.cpp
)
target_include_directories(far_core PRIVATE include)

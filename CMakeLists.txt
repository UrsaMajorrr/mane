cmake_minimum_required(VERSION 3.25)
project(mane LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

find_package(Python 3.11 COMPONENTS Interpreter Development.Module REQUIRED)

if(NOT nanobind_ROOT)
  execute_process(
    COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
    OUTPUT_STRIP_TRAILING_WHITESPACE
    OUTPUT_VARIABLE nanobind_ROOT
    COMMAND_ERROR_IS_FATAL ANY)
endif()
find_package(nanobind CONFIG REQUIRED)

if(NOT MLX_ROOT)
  execute_process(
    COMMAND "${Python_EXECUTABLE}" -c "import mlx, pathlib; print(pathlib.Path(list(mlx.__path__)[0]).resolve())"
    OUTPUT_STRIP_TRAILING_WHITESPACE
    OUTPUT_VARIABLE MLX_ROOT
    COMMAND_ERROR_IS_FATAL ANY)
endif()
find_package(MLX CONFIG REQUIRED)

# Pure C++20 functional core library (usable standalone without Python)
add_library(
  mane_core STATIC
  csrc/mane/strategies.cpp
  csrc/mane/benchmarks.cpp
  csrc/mane/neat.cpp
  csrc/mane/hyperneat.cpp
  csrc/mane/es_hyperneat.cpp
  csrc/mane/hypernetwork.cpp
  csrc/mane/cppn.cpp
  csrc/mane/robots.cpp
  csrc/mane/novelty.cpp
  csrc/mane/map_elites.cpp
  csrc/mane/qd_emitters.cpp
  csrc/mane/dip.cpp
  csrc/mane/codeepneat.cpp
  csrc/mane/rtneat.cpp
  csrc/mane/cppn3d.cpp
  csrc/mane/nca.cpp
  csrc/mane/ndp.cpp
  csrc/mane/poet.cpp
  csrc/mane/enas.cpp
  csrc/mane/metalearn.cpp
  csrc/mane/es_maml.cpp
  csrc/mane/adaptive_ntm.cpp
  csrc/mane/genai.cpp
  csrc/mane/sodarace.cpp
)
target_include_directories(mane_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/csrc)
target_link_libraries(mane_core PUBLIC mlx)
target_compile_options(mane_core PRIVATE -O3 -Wall -Wextra -Wno-unused-parameter)

# Zero-copy nanobind Python extension sharing MLX's nanobind domain
nanobind_add_module(
  _core
  NB_STATIC
  LTO
  NOMINSIZE
  NB_DOMAIN
  mlx
  csrc/bindings.cpp
)
target_link_libraries(_core PRIVATE mane_core mlx)
target_compile_options(_core PRIVATE -O3 -Wall -Wextra -Wno-unused-parameter)

if(APPLE)
  set_target_properties(
    _core
    PROPERTIES
    BUILD_WITH_INSTALL_RPATH TRUE
    INSTALL_RPATH "@loader_path;@loader_path/../mlx/lib;${MLX_LIBRARY_DIRS}"
  )
elseif(UNIX)
  set_target_properties(
    _core
    PROPERTIES
    BUILD_WITH_INSTALL_RPATH TRUE
    INSTALL_RPATH "$ORIGIN;$ORIGIN/../mlx/lib;${MLX_LIBRARY_DIRS}"
  )
endif()

install(TARGETS _core LIBRARY DESTINATION mane)

# A single manifest determines linking, Python registration order and native test names.
# Dependencies defining shared Python types must be registered before their consumers.
set(components
  expression pareto hardware occupancy microarch layout operators stages graph
  inference routing distributed training fleet schedule nongemm
  discovery precision monoids compiler fusion launch pipeline
  statistics calibration witness parity liveness evidence ptx dependencies program
)
add_library(proofline_kernel STATIC)
add_library(proofline::kernel ALIAS proofline_kernel)
target_compile_features(proofline_kernel PUBLIC cxx_std_23)
target_sources(proofline_kernel
  PRIVATE
    src/hardware/nonnegative.cpp
    src/fleet/pipeline.cpp
    src/fleet/queue.cpp
    src/fleet/service.cpp
    src/witness/matching.cpp
  PUBLIC FILE_SET HEADERS BASE_DIRS include FILES
    include/proofline/decimal.hpp
    include/proofline/inference_memory.hpp
    include/proofline/matching.hpp
    include/proofline/projection_lp.hpp
    include/proofline/roofline.hpp
    include/proofline/storage.hpp
    include/proofline/topology.hpp
)
set_target_properties(proofline_kernel PROPERTIES
  CXX_EXTENSIONS OFF
  POSITION_INDEPENDENT_CODE ON
  CXX_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN ON
  EXPORT_NAME kernel
)
if(MSVC)
  target_compile_options(proofline_kernel PRIVATE /utf-8 /permissive-)
endif()

foreach(name IN LISTS components)
  target_sources(proofline_kernel PRIVATE src/${name}.cpp
    PUBLIC FILE_SET HEADERS FILES include/proofline/${name}.hpp)
  list(APPEND bridges python/${name}.cpp)
  string(APPEND registry "PROOFLINE_BIND(${name})\n")
  if(BUILD_TESTING)
    add_executable(test_${name} tests/${name}.cpp)
    target_link_libraries(test_${name} PRIVATE proofline::kernel)
    target_compile_options(test_${name} PRIVATE "$<IF:$<CXX_COMPILER_ID:MSVC>,/UNDEBUG,-UNDEBUG>")
    add_test(NAME kernel.${name} COMMAND test_${name})
  endif()
endforeach()

if(PROOFLINE_BUILD_PYTHON)
  find_package(Python 3.10 REQUIRED COMPONENTS Interpreter Development.Module)
  # CMake packages provided by the caller take priority. A plain pip install
  # in the selected Python environment should also work with the dev preset.
  find_package(pybind11 3 CONFIG QUIET)
  if(NOT pybind11_FOUND)
    execute_process(
      COMMAND "${Python_EXECUTABLE}" -m pybind11 --cmakedir
      OUTPUT_VARIABLE pybind11_cmake_dir
      OUTPUT_STRIP_TRAILING_WHITESPACE
      ERROR_QUIET
    )
    find_package(pybind11 3 CONFIG REQUIRED HINTS "${pybind11_cmake_dir}")
  endif()
  file(GENERATE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/registry.inc" CONTENT "${registry}")
  pybind11_add_module(_native MODULE NO_EXTRAS python/module.cpp ${bridges})
  target_include_directories(_native PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
  target_link_libraries(_native PRIVATE proofline::kernel)
  target_precompile_headers(_native PRIVATE <pybind11/pybind11.h> <pybind11/stl.h>)
  # Control peak memory usage on high-core-count wheel builders.
  set_property(GLOBAL APPEND PROPERTY JOB_POOLS bridge_pool=6)
  set_target_properties(_native PROPERTIES
    CXX_EXTENSIONS OFF JOB_POOL_COMPILE bridge_pool VISIBILITY_INLINES_HIDDEN ON
  )
  if(MSVC)
    target_compile_options(_native PRIVATE /bigobj /utf-8)
  endif()
  install(TARGETS _native LIBRARY DESTINATION proofline RUNTIME DESTINATION proofline)
endif()

if(NOT SKBUILD AND PROJECT_IS_TOP_LEVEL)
  include(GNUInstallDirs)
  install(TARGETS proofline_kernel EXPORT ProoflineTargets FILE_SET HEADERS)
  install(EXPORT ProoflineTargets FILE ProoflineConfig.cmake
          NAMESPACE proofline:: DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/Proofline)
endif()

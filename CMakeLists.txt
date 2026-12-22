cmake_minimum_required(VERSION 3.23...4.2)
project(Proofline LANGUAGES CXX)

option(PROOFLINE_BUILD_PYTHON "Build the CPython extension" ON)
option(BUILD_TESTING "Build native unit tests" ${PROJECT_IS_TOP_LEVEL})
# The public API uses normal headers, not C++ named modules. In particular
# this keeps plain Ninja builds working on hosts without clang-scan-deps.
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)
include(CTest)
add_subdirectory(cpp)

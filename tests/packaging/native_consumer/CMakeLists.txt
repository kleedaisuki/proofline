cmake_minimum_required(VERSION 3.23)
project(ProoflineConsumer LANGUAGES CXX)

# Only the installed package supplies include paths, C++ standard and linkage.
find_package(Proofline CONFIG REQUIRED)
add_executable(plan main.cpp)
target_link_libraries(plan PRIVATE proofline::kernel)
enable_testing()
add_test(NAME consumer.plan COMMAND plan)

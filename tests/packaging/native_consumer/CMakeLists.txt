cmake_minimum_required(VERSION 3.23)
project(ProoflineConsumer LANGUAGES CXX)

# Only the installed package supplies include paths, C++ standard and linkage.
find_package(Proofline CONFIG REQUIRED)
add_executable(plan main.cpp)
target_link_libraries(plan PRIVATE proofline::kernel)
enable_testing()
add_test(NAME consumer.plan COMMAND plan)

# A separate SDK consumer exercises composition and generated source
# using only the installed include tree and native library.
add_executable(study study.cpp)
target_link_libraries(study PRIVATE proofline::engine)
add_test(NAME consumer.study COMMAND study)

# A source-independent frontend can query the same GPU regions without Python.
add_executable(regions regions.cpp)
target_link_libraries(regions PRIVATE proofline::engine)
add_test(NAME consumer.regions COMMAND regions)

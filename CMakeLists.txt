cmake_minimum_required(VERSION 3.20)
project(gfx1010_dot_probes LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_program(LLVM_MC NAMES llvm-mc-21 llvm-mc REQUIRED)
find_program(LLD NAMES ld.lld-21 ld.lld REQUIRED)
find_package(Python3 REQUIRED COMPONENTS Interpreter)
add_custom_command(OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/kernels.hsaco"
    COMMAND "${LLVM_MC}" -triple=amdgcn-amd-amdhsa -mcpu=gfx1010
        --amdhsa-code-object-version=4 -filetype=obj
        "${CMAKE_CURRENT_SOURCE_DIR}/kernels.S" -o kernels.o
    COMMAND "${LLD}" -shared kernels.o -o kernels.hsaco
    DEPENDS kernels.S VERBATIM)
add_custom_target(kernels ALL DEPENDS "${CMAKE_CURRENT_BINARY_DIR}/kernels.hsaco")

add_executable(reference_tests tests/reference_tests.cpp)
target_include_directories(reference_tests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_options(reference_tests PRIVATE -Wall -Wextra -Wpedantic)

option(BUILD_HSA_LAUNCHER "Build the launcher (requires ROCr headers and library)" ON)
if(BUILD_HSA_LAUNCHER)
    find_path(HSA_INCLUDE_DIR hsa/hsa.h REQUIRED)
    find_library(HSA_LIBRARY NAMES hsa-runtime64 REQUIRED)
    find_package(Threads REQUIRED)
    add_executable(probe probe.cpp)
    target_include_directories(probe SYSTEM PRIVATE "${HSA_INCLUDE_DIR}")
    target_link_libraries(probe PRIVATE "${HSA_LIBRARY}" Threads::Threads)
    target_compile_options(probe PRIVATE -Wall -Wextra -Wpedantic)
    add_dependencies(probe kernels)
endif()

enable_testing()
add_test(NAME cpu_references COMMAND reference_tests)
add_test(NAME kernel_encodings COMMAND "${Python3_EXECUTABLE}"
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/verify_kernels.py"
    "${CMAKE_CURRENT_BINARY_DIR}/kernels.hsaco")
add_test(NAME reject_changed_descriptor COMMAND "${Python3_EXECUTABLE}"
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_verifier.py"
    "${CMAKE_CURRENT_BINARY_DIR}/kernels.hsaco")
if(BUILD_HSA_LAUNCHER)
    add_test(NAME launcher_cli COMMAND "${Python3_EXECUTABLE}"
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_launcher.py" "$<TARGET_FILE:probe>")
endif()

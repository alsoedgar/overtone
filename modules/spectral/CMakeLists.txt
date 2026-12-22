cmake_minimum_required(VERSION 3.20)

if(NOT TARGET ovt_core)
    project(ovt_spectral LANGUAGES CXX)
    set(CMAKE_CXX_STANDARD 20)
    set(CMAKE_CXX_STANDARD_REQUIRED ON)
    set(CMAKE_CXX_EXTENSIONS OFF)

    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        add_compile_options(-Wall -Wextra -Wpedantic)
    elseif(MSVC)
        add_compile_options(/W4 /permissive-)
    endif()

    option(OVERTONE_BUILD_TESTS "Build unit tests" ON)
    if(OVERTONE_BUILD_TESTS)
        enable_testing()
    endif()

    add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../../core"
                     "${CMAKE_CURRENT_BINARY_DIR}/core_build")
endif()

add_library(ovt_spectral STATIC
    src/cqt.cpp
    src/peak_refinement.cpp
)

target_include_directories(ovt_spectral
    PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
)

target_link_libraries(ovt_spectral
    PUBLIC
        ovt_core
)

if(NOT DEFINED OVERTONE_BUILD_TESTS OR OVERTONE_BUILD_TESTS)
    add_executable(test_spectral tests/test_spectral.cpp)
    target_link_libraries(test_spectral PRIVATE ovt_spectral)
    add_test(NAME spectral_unit_tests COMMAND test_spectral)
endif()

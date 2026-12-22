cmake_minimum_required(VERSION 3.20)

if(NOT TARGET mna_core)
    project(mna_spectral LANGUAGES CXX)
    set(CMAKE_CXX_STANDARD 20)
    set(CMAKE_CXX_STANDARD_REQUIRED ON)
    set(CMAKE_CXX_EXTENSIONS OFF)

    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        add_compile_options(-Wall -Wextra -Wpedantic)
    elseif(MSVC)
        add_compile_options(/W4 /permissive-)
    endif()

    option(MUSICNOTEAI_BUILD_TESTS "Build unit tests" ON)
    if(MUSICNOTEAI_BUILD_TESTS)
        enable_testing()
    endif()

    add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../../core"
                     "${CMAKE_CURRENT_BINARY_DIR}/core_build")
endif()

add_library(mna_spectral STATIC
    src/cqt.cpp
    src/peak_refinement.cpp
)

target_include_directories(mna_spectral
    PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
)

target_link_libraries(mna_spectral
    PUBLIC
        mna_core
)

if(NOT DEFINED MUSICNOTEAI_BUILD_TESTS OR MUSICNOTEAI_BUILD_TESTS)
    add_executable(test_spectral tests/test_spectral.cpp)
    target_link_libraries(test_spectral PRIVATE mna_spectral)
    add_test(NAME spectral_unit_tests COMMAND test_spectral)
endif()

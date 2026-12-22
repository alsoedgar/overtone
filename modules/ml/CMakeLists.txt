if(NOT TARGET ovt_core)
    cmake_minimum_required(VERSION 3.20)
    project(ovt_ml LANGUAGES CXX)

    set(CMAKE_CXX_STANDARD 20)
    set(CMAKE_CXX_STANDARD_REQUIRED ON)
    set(CMAKE_CXX_EXTENSIONS OFF)

    option(OVERTONE_BUILD_TESTS "Build unit and integration tests" ON)

    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        add_compile_options(-Wall -Wextra -Wpedantic)
    elseif(MSVC)
        add_compile_options(/W4 /permissive-)
    endif()

    if(OVERTONE_BUILD_TESTS)
        enable_testing()
    endif()

    add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../../core"
                     "${CMAKE_CURRENT_BINARY_DIR}/core_build")
endif()

add_library(ovt_ml STATIC
    src/tensor.cpp
    src/layers.cpp
    src/losses.cpp
    src/optimizer.cpp
    src/serialization.cpp
)

target_include_directories(ovt_ml
    PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
)

target_link_libraries(ovt_ml
    PUBLIC
        ovt_core
)

if(OVERTONE_BUILD_TESTS)
    add_executable(test_ml tests/test_ml.cpp)
    target_link_libraries(test_ml PRIVATE ovt_ml)
    add_test(NAME ml_unit_tests COMMAND test_ml)
endif()

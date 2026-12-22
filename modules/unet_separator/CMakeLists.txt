if(NOT TARGET mna_core)
    cmake_minimum_required(VERSION 3.20)
    project(mna_unet_separator LANGUAGES CXX)

    set(CMAKE_CXX_STANDARD 20)
    set(CMAKE_CXX_STANDARD_REQUIRED ON)
    set(CMAKE_CXX_EXTENSIONS OFF)

    option(MUSICNOTEAI_BUILD_TESTS "Build unit and integration tests" ON)

    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        add_compile_options(-Wall -Wextra -Wpedantic)
    elseif(MSVC)
        add_compile_options(/W4 /permissive-)
    endif()

    if(MUSICNOTEAI_BUILD_TESTS)
        enable_testing()
    endif()

    add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../../core"
                     "${CMAKE_CURRENT_BINARY_DIR}/core_build")
endif()

if(NOT TARGET mna_ml)
    add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../ml"
                     "${CMAKE_CURRENT_BINARY_DIR}/ml_build")
endif()

add_library(mna_unet_separator STATIC
    src/spectral_unet.cpp
    src/dataset.cpp
)

target_include_directories(mna_unet_separator
    PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src"
)

target_link_libraries(mna_unet_separator
    PUBLIC
        mna_core
        mna_ml
)

add_executable(train_unet src/train_unet.cpp)
target_include_directories(train_unet PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_link_libraries(train_unet PRIVATE mna_unet_separator)

if(MUSICNOTEAI_BUILD_TESTS)
    add_executable(test_unet_separator tests/test_unet_separator.cpp)
    target_include_directories(test_unet_separator
        PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_link_libraries(test_unet_separator PRIVATE mna_unet_separator)
    target_compile_definitions(test_unet_separator
        PRIVATE
            MNA_UNET_MODEL_PATH="${CMAKE_CURRENT_SOURCE_DIR}/models/unet_synth.mnamlw")
    add_test(NAME unet_separator_unit_tests COMMAND test_unet_separator)
endif()

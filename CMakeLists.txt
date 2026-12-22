cmake_minimum_required(VERSION 3.20)
project(musicnoteai VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(MUSICNOTEAI_BUILD_TESTS "Build unit and integration tests" ON)
option(MUSICNOTEAI_USE_ONNXRUNTIME "Enable optional ONNX Runtime hooks for separation/transcription" OFF)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    add_compile_options(-Wall -Wextra -Wpedantic)
elseif(MSVC)
    add_compile_options(/W4 /permissive-)
endif()

if(MUSICNOTEAI_BUILD_TESTS)
    enable_testing()
endif()

if(MUSICNOTEAI_USE_ONNXRUNTIME)
    find_path(ONNXRUNTIME_INCLUDE_DIR onnxruntime_cxx_api.h
        HINTS ENV ONNXRUNTIME_ROOT "${ONNXRUNTIME_ROOT}"
        PATH_SUFFIXES include include/onnxruntime)
    find_library(ONNXRUNTIME_LIBRARY onnxruntime
        HINTS ENV ONNXRUNTIME_ROOT "${ONNXRUNTIME_ROOT}"
        PATH_SUFFIXES lib)
    if(ONNXRUNTIME_INCLUDE_DIR AND ONNXRUNTIME_LIBRARY)
        message(STATUS "ONNX Runtime enabled: ${ONNXRUNTIME_LIBRARY}")
        add_library(mna_onnxruntime INTERFACE)
        target_include_directories(mna_onnxruntime INTERFACE "${ONNXRUNTIME_INCLUDE_DIR}")
        target_link_libraries(mna_onnxruntime INTERFACE "${ONNXRUNTIME_LIBRARY}")
        target_compile_definitions(mna_onnxruntime INTERFACE MNA_USE_ONNXRUNTIME=1)
    else()
        message(FATAL_ERROR "MUSICNOTEAI_USE_ONNXRUNTIME=ON, but ONNX Runtime was not found. Set -DONNXRUNTIME_ROOT=<path>.")
    endif()
endif()

add_subdirectory(core)

# Auto-discover independently developed feature modules (conflict-free merges).
foreach(STAGE spectral ml recognition separation transcription notation unet_separator cnn_transcriber)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/modules/${STAGE}/CMakeLists.txt")
        message(STATUS "Adding module: ${STAGE}")
        add_subdirectory("modules/${STAGE}")
    endif()
endforeach()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/cli/CMakeLists.txt")
    add_subdirectory(cli)
endif()

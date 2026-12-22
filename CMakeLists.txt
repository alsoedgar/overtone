cmake_minimum_required(VERSION 3.20)
project(overtone VERSION 0.4.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(OVERTONE_BUILD_TESTS "Build unit and integration tests" ON)
option(OVERTONE_BUILD_WEB "Build optional loopback HTTP/SSE browser UI" ON)
option(OVERTONE_USE_MINIAUDIO "Enable optional native microphone and WASAPI loopback capture via miniaudio" OFF)
option(OVERTONE_USE_ONNXRUNTIME "Enable optional ONNX Runtime hooks for separation/transcription" OFF)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    add_compile_options(-Wall -Wextra -Wpedantic)
elseif(MSVC)
    add_compile_options(/W4 /permissive-)
endif()

if(OVERTONE_BUILD_TESTS)
    enable_testing()
endif()

if(OVERTONE_USE_ONNXRUNTIME)
    find_path(ONNXRUNTIME_INCLUDE_DIR onnxruntime_cxx_api.h
        HINTS ENV ONNXRUNTIME_ROOT "${ONNXRUNTIME_ROOT}"
        PATH_SUFFIXES include include/onnxruntime)
    find_library(ONNXRUNTIME_LIBRARY onnxruntime
        HINTS ENV ONNXRUNTIME_ROOT "${ONNXRUNTIME_ROOT}"
        PATH_SUFFIXES lib)
    if(ONNXRUNTIME_INCLUDE_DIR AND ONNXRUNTIME_LIBRARY)
        message(STATUS "ONNX Runtime enabled: ${ONNXRUNTIME_LIBRARY}")
        add_library(ovt_onnxruntime INTERFACE)
        target_include_directories(ovt_onnxruntime INTERFACE "${ONNXRUNTIME_INCLUDE_DIR}")
        target_link_libraries(ovt_onnxruntime INTERFACE "${ONNXRUNTIME_LIBRARY}")
        target_compile_definitions(ovt_onnxruntime INTERFACE OVT_USE_ONNXRUNTIME=1)
    else()
        message(FATAL_ERROR "OVERTONE_USE_ONNXRUNTIME=ON, but ONNX Runtime was not found. Set -DONNXRUNTIME_ROOT=<path>.")
    endif()
endif()

add_subdirectory(core)

# Auto-discover independently developed feature modules (conflict-free merges).
foreach(STAGE spectral ml recognition separation transcription notation unet_separator cnn_transcriber analysis terminal_viz audio_capture web_ui)
    if(STAGE STREQUAL "web_ui" AND NOT OVERTONE_BUILD_WEB)
        continue()
    endif()
    if(STAGE STREQUAL "audio_capture" AND NOT OVERTONE_USE_MINIAUDIO)
        continue()
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/modules/${STAGE}/CMakeLists.txt")
        message(STATUS "Adding module: ${STAGE}")
        add_subdirectory("modules/${STAGE}")
    endif()
endforeach()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/cli/CMakeLists.txt")
    add_subdirectory(cli)
endif()

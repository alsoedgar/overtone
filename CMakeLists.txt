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
    set(_ovt_ort_hints "")
    if(ONNXRUNTIME_ROOT)
        list(APPEND _ovt_ort_hints "${ONNXRUNTIME_ROOT}")
    endif()
    if(DEFINED ENV{ONNXRUNTIME_ROOT} AND NOT "$ENV{ONNXRUNTIME_ROOT}" STREQUAL "")
        list(APPEND _ovt_ort_hints "$ENV{ONNXRUNTIME_ROOT}")
    endif()

    find_path(ONNXRUNTIME_INCLUDE_DIR onnxruntime_cxx_api.h
        HINTS ${_ovt_ort_hints}
        PATH_SUFFIXES include include/onnxruntime)

    if(MINGW)
        find_file(ONNXRUNTIME_GNU_LIB
            NAMES libonnxruntime.a
            HINTS ${_ovt_ort_hints}
            PATH_SUFFIXES lib)
        find_file(ONNXRUNTIME_DLL_IMPORT_LIB
            NAMES libonnxruntime.dll.a
            HINTS ${_ovt_ort_hints}
            PATH_SUFFIXES lib)
        find_file(ONNXRUNTIME_DLL
            NAMES onnxruntime.dll
            HINTS ${_ovt_ort_hints}
            PATH_SUFFIXES lib bin)
        if(ONNXRUNTIME_DLL)
            set(OVERTONE_ONNXRUNTIME_DLL "${ONNXRUNTIME_DLL}" CACHE FILEPATH
                "Path to onnxruntime.dll for runtime deployment" FORCE)
        endif()

        if(ONNXRUNTIME_GNU_LIB)
            set(ONNXRUNTIME_LIBRARY "${ONNXRUNTIME_GNU_LIB}")
        elseif(ONNXRUNTIME_DLL_IMPORT_LIB)
            set(ONNXRUNTIME_LIBRARY "${ONNXRUNTIME_DLL_IMPORT_LIB}")
        elseif(ONNXRUNTIME_INCLUDE_DIR AND ONNXRUNTIME_DLL)
            get_filename_component(_ovt_cxx_dir "${CMAKE_CXX_COMPILER}" DIRECTORY)
            find_program(GENDEF_EXECUTABLE gendef HINTS "${_ovt_cxx_dir}")
            find_program(DLLTOOL_EXECUTABLE dlltool HINTS "${_ovt_cxx_dir}")
            set(_ovt_ort_def "${CMAKE_BINARY_DIR}/onnxruntime.def")
            set(_ovt_ort_implib "${CMAKE_BINARY_DIR}/libonnxruntime.a")
            if(GENDEF_EXECUTABLE AND DLLTOOL_EXECUTABLE)
                if(NOT EXISTS "${_ovt_ort_implib}" OR
                   "${ONNXRUNTIME_DLL}" IS_NEWER_THAN "${_ovt_ort_implib}")
                    execute_process(
                        COMMAND "${GENDEF_EXECUTABLE}" - "${ONNXRUNTIME_DLL}"
                        OUTPUT_FILE "${_ovt_ort_def}"
                        RESULT_VARIABLE _ovt_gendef_res
                        ERROR_VARIABLE _ovt_gendef_err)
                    if(NOT _ovt_gendef_res EQUAL 0)
                        message(FATAL_ERROR
                            "gendef failed for ${ONNXRUNTIME_DLL}: ${_ovt_gendef_err}")
                    endif()
                    execute_process(
                        COMMAND "${DLLTOOL_EXECUTABLE}" -d "${_ovt_ort_def}"
                            -l "${_ovt_ort_implib}" -D onnxruntime.dll
                        RESULT_VARIABLE _ovt_dlltool_res
                        ERROR_VARIABLE _ovt_dlltool_err)
                    if(NOT _ovt_dlltool_res EQUAL 0 OR NOT EXISTS "${_ovt_ort_implib}")
                        message(FATAL_ERROR
                            "dlltool failed for ${_ovt_ort_def}: ${_ovt_dlltool_err}")
                    endif()
                endif()
                set(ONNXRUNTIME_LIBRARY "${_ovt_ort_implib}")
            else()
                message(FATAL_ERROR
                    "OVERTONE_USE_ONNXRUNTIME=ON on MinGW-w64 found "
                    "${ONNXRUNTIME_DLL} without libonnxruntime.a, and "
                    "gendef/dlltool were not found. Generate the GNU import "
                    "library manually:\n"
                    "  gendef - \"${ONNXRUNTIME_DLL}\" > \"${_ovt_ort_def}\"\n"
                    "  dlltool -d \"${_ovt_ort_def}\" -l \"${_ovt_ort_implib}\" "
                    "-D onnxruntime.dll\n"
                    "Then place libonnxruntime.a in the ONNX Runtime lib "
                    "directory and re-run CMake.")
            endif()
        endif()
    else()
        find_library(ONNXRUNTIME_LIBRARY onnxruntime
            HINTS ${_ovt_ort_hints}
            PATH_SUFFIXES lib)
    endif()

    if(ONNXRUNTIME_INCLUDE_DIR AND ONNXRUNTIME_LIBRARY)
        message(STATUS "ONNX Runtime enabled: ${ONNXRUNTIME_LIBRARY}")
        add_library(ovt_onnxruntime INTERFACE)
        target_include_directories(ovt_onnxruntime SYSTEM INTERFACE
            "${ONNXRUNTIME_INCLUDE_DIR}")
        target_link_libraries(ovt_onnxruntime INTERFACE "${ONNXRUNTIME_LIBRARY}")
        target_compile_definitions(ovt_onnxruntime INTERFACE OVT_USE_ONNXRUNTIME=1)
    elseif(MINGW)
        message(FATAL_ERROR
            "OVERTONE_USE_ONNXRUNTIME=ON on MinGW-w64, but ONNX Runtime "
            "headers and libonnxruntime.a (or onnxruntime.dll) were not found. "
            "Set -DONNXRUNTIME_ROOT=<path>.")
    else()
        message(FATAL_ERROR
            "OVERTONE_USE_ONNXRUNTIME=ON, but ONNX Runtime was not found. "
            "Set -DONNXRUNTIME_ROOT=<path>.")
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

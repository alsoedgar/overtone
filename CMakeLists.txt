cmake_minimum_required(VERSION 3.20)
project(overtone VERSION 0.4.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(OVERTONE_BUILD_TESTS "Build unit and integration tests" ON)
option(OVERTONE_BUILD_WEB "Build optional loopback HTTP/SSE browser UI" ON)
option(OVERTONE_USE_MINIAUDIO "Enable optional native microphone and WASAPI loopback capture via miniaudio" OFF)
set(OVERTONE_USE_ONNXRUNTIME "AUTO" CACHE STRING
    "ONNX Runtime mode for separation/transcription: AUTO, ON, or OFF")
set_property(CACHE OVERTONE_USE_ONNXRUNTIME PROPERTY STRINGS AUTO ON OFF)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    add_compile_options(-Wall -Wextra -Wpedantic)
elseif(MSVC)
    add_compile_options(/W4 /permissive-)
endif()

if(OVERTONE_BUILD_TESTS)
    enable_testing()
endif()

string(TOUPPER "${OVERTONE_USE_ONNXRUNTIME}" _ovt_ort_mode)
if(_ovt_ort_mode STREQUAL "" OR _ovt_ort_mode STREQUAL "AUTO")
    set(_ovt_ort_mode "AUTO")
elseif(_ovt_ort_mode STREQUAL "ON" OR _ovt_ort_mode STREQUAL "TRUE" OR
       _ovt_ort_mode STREQUAL "YES" OR _ovt_ort_mode STREQUAL "1")
    set(_ovt_ort_mode "ON")
elseif(_ovt_ort_mode STREQUAL "OFF" OR _ovt_ort_mode STREQUAL "FALSE" OR
       _ovt_ort_mode STREQUAL "NO" OR _ovt_ort_mode STREQUAL "0")
    set(_ovt_ort_mode "OFF")
else()
    message(FATAL_ERROR
        "Invalid OVERTONE_USE_ONNXRUNTIME='${OVERTONE_USE_ONNXRUNTIME}'. "
        "Expected AUTO, ON, or OFF.")
endif()

set(OVERTONE_DIRECTML_DLL "" CACHE FILEPATH
    "Optional DirectML.dll for ONNX Runtime DirectML")
set(OVERTONE_ONNXRUNTIME_RUNTIME_DLLS "" CACHE INTERNAL
    "ONNX Runtime DLLs to copy alongside executables")

function(overtone_copy_onnx_dlls target_name)
    if(NOT WIN32)
        return()
    endif()
    set(_ovt_existing_dlls "")
    foreach(_ovt_dll IN LISTS OVERTONE_ONNXRUNTIME_RUNTIME_DLLS)
        if(EXISTS "${_ovt_dll}")
            list(APPEND _ovt_existing_dlls "${_ovt_dll}")
        endif()
    endforeach()
    if(_ovt_existing_dlls)
        add_custom_command(TARGET ${target_name} POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                ${_ovt_existing_dlls}
                "$<TARGET_FILE_DIR:${target_name}>"
            COMMENT "Copying ONNX Runtime DLLs alongside ${target_name}")
    endif()
endfunction()

if(_ovt_ort_mode STREQUAL "OFF")
    set(OVERTONE_ONNXRUNTIME_DLL "" CACHE FILEPATH
        "Path to onnxruntime.dll for runtime deployment" FORCE)
    set(OVERTONE_ONNXRUNTIME_RUNTIME_DLLS "" CACHE INTERNAL
        "ONNX Runtime DLLs to copy alongside executables" FORCE)
    message(STATUS "ONNX Runtime disabled (OVERTONE_USE_ONNXRUNTIME=OFF)")
else()
    set(_ovt_ort_hints "")
    if(ONNXRUNTIME_ROOT)
        list(APPEND _ovt_ort_hints "${ONNXRUNTIME_ROOT}")
    endif()
    if(DEFINED ENV{ONNXRUNTIME_ROOT} AND NOT "$ENV{ONNXRUNTIME_ROOT}" STREQUAL "")
        list(APPEND _ovt_ort_hints "$ENV{ONNXRUNTIME_ROOT}")
    endif()
    list(APPEND _ovt_ort_hints
        "${CMAKE_SOURCE_DIR}/tools/onnxruntime-cuda"
        "${CMAKE_SOURCE_DIR}/tools/onnxruntime"
        "${CMAKE_SOURCE_DIR}/third_party/onnxruntime")

    # Re-probe if ONNXRUNTIME_ROOT changed or a previous configure cached
    # *-NOTFOUND (e.g. before setup-onnx.ps1 ran).
    set(_ovt_ort_root_sig "${ONNXRUNTIME_ROOT}|$ENV{ONNXRUNTIME_ROOT}")
    set(_ovt_force_reprobe FALSE)
    if(NOT DEFINED _OVT_LAST_ONNXRUNTIME_ROOT OR
       NOT "${_OVT_LAST_ONNXRUNTIME_ROOT}" STREQUAL "${_ovt_ort_root_sig}")
        set(_ovt_force_reprobe TRUE)
        set(_OVT_LAST_ONNXRUNTIME_ROOT "${_ovt_ort_root_sig}" CACHE INTERNAL
            "Last ONNXRUNTIME_ROOT signature used to probe ONNX Runtime" FORCE)
    endif()
    foreach(_ovt_cache_var
            ONNXRUNTIME_INCLUDE_DIR
            ONNXRUNTIME_GNU_LIB
            ONNXRUNTIME_DLL_IMPORT_LIB
            ONNXRUNTIME_LIBRARY
            ONNXRUNTIME_DLL
            ONNXRUNTIME_PROVIDERS_SHARED_DLL
            ONNXRUNTIME_PROVIDERS_CUDA_DLL
            _ovt_auto_directml_dll)
        if(_ovt_force_reprobe OR NOT ${_ovt_cache_var})
            unset(${_ovt_cache_var} CACHE)
        endif()
    endforeach()

    set(_ovt_find_mode_arg "")
    if(_ovt_ort_mode STREQUAL "AUTO")
        set(_ovt_find_mode_arg NO_DEFAULT_PATH)
    endif()

    find_path(ONNXRUNTIME_INCLUDE_DIR onnxruntime_cxx_api.h
        HINTS ${_ovt_ort_hints}
        PATH_SUFFIXES include include/onnxruntime build/native/include
        ${_ovt_find_mode_arg})

    if(WIN32)
        find_file(ONNXRUNTIME_DLL
            NAMES onnxruntime.dll
            HINTS ${_ovt_ort_hints}
            PATH_SUFFIXES lib bin runtimes/win-x64/native
            ${_ovt_find_mode_arg})
        if(ONNXRUNTIME_DLL)
            set(OVERTONE_ONNXRUNTIME_DLL "${ONNXRUNTIME_DLL}" CACHE FILEPATH
                "Path to onnxruntime.dll for runtime deployment" FORCE)
        else()
            set(OVERTONE_ONNXRUNTIME_DLL "" CACHE FILEPATH
                "Path to onnxruntime.dll for runtime deployment" FORCE)
        endif()

        set(_ovt_resolved_directml "")
        if(OVERTONE_DIRECTML_DLL AND EXISTS "${OVERTONE_DIRECTML_DLL}")
            set(_ovt_resolved_directml "${OVERTONE_DIRECTML_DLL}")
        else()
            find_file(_ovt_auto_directml_dll
                NAMES DirectML.dll
                HINTS ${_ovt_ort_hints}
                PATH_SUFFIXES lib bin runtimes/win-x64/native
                ${_ovt_find_mode_arg})
            if(_ovt_auto_directml_dll)
                set(_ovt_resolved_directml "${_ovt_auto_directml_dll}")
            endif()
        endif()

        find_file(ONNXRUNTIME_PROVIDERS_SHARED_DLL
            NAMES onnxruntime_providers_shared.dll
            HINTS ${_ovt_ort_hints}
            PATH_SUFFIXES lib bin runtimes/win-x64/native
            ${_ovt_find_mode_arg})
        find_file(ONNXRUNTIME_PROVIDERS_CUDA_DLL
            NAMES onnxruntime_providers_cuda.dll
            HINTS ${_ovt_ort_hints}
            PATH_SUFFIXES lib bin runtimes/win-x64/native
            ${_ovt_find_mode_arg})
    endif()

    set(_ovt_ort_error "")
    if(MINGW)
        find_file(ONNXRUNTIME_GNU_LIB
            NAMES libonnxruntime.a
            HINTS ${_ovt_ort_hints}
            PATH_SUFFIXES lib
            ${_ovt_find_mode_arg})
        find_file(ONNXRUNTIME_DLL_IMPORT_LIB
            NAMES libonnxruntime.dll.a
            HINTS ${_ovt_ort_hints}
            PATH_SUFFIXES lib
            ${_ovt_find_mode_arg})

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
                        set(_ovt_ort_error
                            "gendef failed for ${ONNXRUNTIME_DLL}: ${_ovt_gendef_err}")
                    else()
                        execute_process(
                            COMMAND "${DLLTOOL_EXECUTABLE}" -d "${_ovt_ort_def}"
                                -l "${_ovt_ort_implib}" -D onnxruntime.dll
                            RESULT_VARIABLE _ovt_dlltool_res
                            ERROR_VARIABLE _ovt_dlltool_err)
                        if(NOT _ovt_dlltool_res EQUAL 0 OR NOT EXISTS "${_ovt_ort_implib}")
                            set(_ovt_ort_error
                                "dlltool failed for ${_ovt_ort_def}: ${_ovt_dlltool_err}")
                        endif()
                    endif()
                endif()
                if(_ovt_ort_error STREQUAL "" AND EXISTS "${_ovt_ort_implib}")
                    set(ONNXRUNTIME_LIBRARY "${_ovt_ort_implib}")
                endif()
            else()
                set(_ovt_ort_error
                    "MinGW-w64 found ${ONNXRUNTIME_DLL} without libonnxruntime.a, and "
                    "gendef/dlltool were not found. Generate the GNU import library manually:\n"
                    "  gendef - \"${ONNXRUNTIME_DLL}\" > \"${_ovt_ort_def}\"\n"
                    "  dlltool -d \"${_ovt_ort_def}\" -l \"${_ovt_ort_implib}\" -D onnxruntime.dll\n"
                    "Then place libonnxruntime.a in the ONNX Runtime lib directory and re-run CMake.")
            endif()
        endif()
    else()
        find_library(ONNXRUNTIME_LIBRARY
            NAMES onnxruntime
            HINTS ${_ovt_ort_hints}
            PATH_SUFFIXES lib lib64 runtimes/win-x64/native
            ${_ovt_find_mode_arg})
    endif()

    if(ONNXRUNTIME_INCLUDE_DIR AND ONNXRUNTIME_LIBRARY AND _ovt_ort_error STREQUAL "")
        message(STATUS "ONNX Runtime enabled (${_ovt_ort_mode}): ${ONNXRUNTIME_LIBRARY}")
        if(WIN32)
            set(_ovt_runtime_dlls "")
            foreach(_ovt_cand
                    "${OVERTONE_ONNXRUNTIME_DLL}"
                    "${_ovt_resolved_directml}"
                    "${ONNXRUNTIME_PROVIDERS_SHARED_DLL}"
                    "${ONNXRUNTIME_PROVIDERS_CUDA_DLL}")
                if(_ovt_cand AND EXISTS "${_ovt_cand}")
                    list(APPEND _ovt_runtime_dlls "${_ovt_cand}")
                endif()
            endforeach()
            if(ONNXRUNTIME_PROVIDERS_CUDA_DLL AND EXISTS "${ONNXRUNTIME_PROVIDERS_CUDA_DLL}")
                get_filename_component(_ovt_cuda_dll_dir "${ONNXRUNTIME_PROVIDERS_CUDA_DLL}" DIRECTORY)
                file(GLOB _ovt_cuda_deps
                    "${_ovt_cuda_dll_dir}/cublas*.dll"
                    "${_ovt_cuda_dll_dir}/cudart64_*.dll"
                    "${_ovt_cuda_dll_dir}/cudnn*.dll"
                    "${_ovt_cuda_dll_dir}/cufft*.dll"
                    "${_ovt_cuda_dll_dir}/cufftw*.dll"
                    "${_ovt_cuda_dll_dir}/nvblas*.dll"
                    "${_ovt_cuda_dll_dir}/nvJitLink_*.dll"
                    "${_ovt_cuda_dll_dir}/nvrtc*.dll")
                list(SORT _ovt_cuda_deps)
                list(APPEND _ovt_runtime_dlls ${_ovt_cuda_deps})
            endif()
            list(REMOVE_DUPLICATES _ovt_runtime_dlls)
            set(OVERTONE_ONNXRUNTIME_RUNTIME_DLLS "${_ovt_runtime_dlls}" CACHE INTERNAL
                "ONNX Runtime DLLs to copy alongside executables" FORCE)
            if(_ovt_runtime_dlls)
                message(STATUS "ONNX Runtime DLLs to copy: ${_ovt_runtime_dlls}")
            endif()
        endif()
        add_library(ovt_onnxruntime INTERFACE)
        target_include_directories(ovt_onnxruntime SYSTEM INTERFACE
            "${ONNXRUNTIME_INCLUDE_DIR}")
        target_link_libraries(ovt_onnxruntime INTERFACE "${ONNXRUNTIME_LIBRARY}")
        target_compile_definitions(ovt_onnxruntime INTERFACE OVT_USE_ONNXRUNTIME=1)
    elseif(_ovt_ort_mode STREQUAL "ON")
        if(NOT _ovt_ort_error STREQUAL "")
            message(FATAL_ERROR "OVERTONE_USE_ONNXRUNTIME=ON: ${_ovt_ort_error}")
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
    else()
        set(OVERTONE_ONNXRUNTIME_DLL "" CACHE FILEPATH
            "Path to onnxruntime.dll for runtime deployment" FORCE)
        set(OVERTONE_ONNXRUNTIME_RUNTIME_DLLS "" CACHE INTERNAL
            "ONNX Runtime DLLs to copy alongside executables" FORCE)
        if(NOT _ovt_ort_error STREQUAL "")
            message(STATUS "ONNX Runtime auto-detection skipped: ${_ovt_ort_error}")
        else()
            message(STATUS
                "ONNX Runtime not found (OVERTONE_USE_ONNXRUNTIME=AUTO); "
                "building without ONNX Runtime. Run scripts/setup-onnx.ps1 "
                "or pass -DONNXRUNTIME_ROOT=<path> to enable.")
        endif()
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

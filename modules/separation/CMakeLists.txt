add_library(ovt_separation STATIC
    src/hpss_separator.cpp
    src/onnx_demucs_separator.cpp
)

target_include_directories(ovt_separation
    PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
)

target_link_libraries(ovt_separation
    PUBLIC
        ovt_core
)

if(TARGET ovt_onnxruntime)
    target_link_libraries(ovt_separation PUBLIC ovt_onnxruntime)
endif()

if(OVERTONE_BUILD_TESTS)
    add_executable(test_separation tests/test_separation.cpp)
    target_link_libraries(test_separation PRIVATE ovt_separation)
    overtone_copy_onnx_dlls(test_separation)
    add_test(NAME separation_unit_tests COMMAND test_separation)

    set(OVERTONE_TEST_DEMUCS_MODEL "" CACHE FILEPATH
        "Optional HTDemucs ONNX model for the stem reconstruction benchmark")
    if(TARGET ovt_onnxruntime AND OVERTONE_TEST_DEMUCS_MODEL)
        get_filename_component(test_demucs_path "${OVERTONE_TEST_DEMUCS_MODEL}"
                               ABSOLUTE BASE_DIR "${CMAKE_SOURCE_DIR}")
        add_executable(test_stem_mix tests/test_stem_mix.cpp)
        target_link_libraries(test_stem_mix PRIVATE ovt_separation)
        overtone_copy_onnx_dlls(test_stem_mix)
        add_test(NAME separation_model_test
                 COMMAND test_stem_mix "${test_demucs_path}")
    endif()
endif()

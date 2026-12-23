add_library(ovt_transcription STATIC
    src/onset_detector.cpp
    src/yin_tracker.cpp
    src/polyphonic_transcriber.cpp
    src/basic_pitch_decoder.cpp
    src/midi_writer.cpp
)

target_include_directories(ovt_transcription
    PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
)

target_link_libraries(ovt_transcription
    PUBLIC
        ovt_core
)

if(TARGET ovt_onnxruntime)
    target_link_libraries(ovt_transcription PRIVATE ovt_onnxruntime)
endif()

if(OVERTONE_BUILD_TESTS)
    add_executable(test_transcription tests/test_transcription.cpp)
    target_link_libraries(test_transcription PRIVATE ovt_transcription)
    overtone_copy_onnx_dlls(test_transcription)
    add_test(NAME transcription_unit_tests COMMAND test_transcription)

    set(OVERTONE_TEST_BASIC_PITCH_MODEL "" CACHE FILEPATH
        "Optional Basic Pitch ONNX model for transcription model tests")
    if(TARGET ovt_onnxruntime AND OVERTONE_TEST_BASIC_PITCH_MODEL)
        get_filename_component(test_bp_path "${OVERTONE_TEST_BASIC_PITCH_MODEL}"
                               ABSOLUTE BASE_DIR "${CMAKE_SOURCE_DIR}")
        add_executable(test_basic_pitch_model tests/test_basic_pitch_model.cpp)
        target_link_libraries(test_basic_pitch_model PRIVATE ovt_transcription)
        overtone_copy_onnx_dlls(test_basic_pitch_model)
        add_test(NAME transcription_model_test
                 COMMAND test_basic_pitch_model "${test_bp_path}")
    endif()
endif()

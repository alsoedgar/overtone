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
endif()

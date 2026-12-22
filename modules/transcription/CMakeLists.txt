add_library(mna_transcription STATIC
    src/onset_detector.cpp
    src/yin_tracker.cpp
    src/polyphonic_transcriber.cpp
    src/basic_pitch_decoder.cpp
    src/midi_writer.cpp
)

target_include_directories(mna_transcription
    PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
)

target_link_libraries(mna_transcription
    PUBLIC
        mna_core
)

if(TARGET mna_onnxruntime)
    target_link_libraries(mna_transcription PRIVATE mna_onnxruntime)
endif()

if(MUSICNOTEAI_BUILD_TESTS)
    add_executable(test_transcription tests/test_transcription.cpp)
    target_link_libraries(test_transcription PRIVATE mna_transcription)
    add_test(NAME transcription_unit_tests COMMAND test_transcription)
endif()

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
    if(OVERTONE_ONNXRUNTIME_DLL)
        add_custom_command(TARGET test_transcription POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "${OVERTONE_ONNXRUNTIME_DLL}"
                "$<TARGET_FILE_DIR:test_transcription>")
    endif()
    add_test(NAME transcription_unit_tests COMMAND test_transcription)
endif()

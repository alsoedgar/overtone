add_library(ovt_analysis STATIC
    src/json_writer.cpp
    src/live_analyzer.cpp
)

target_include_directories(ovt_analysis
    PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
)

target_link_libraries(ovt_analysis
    PUBLIC
        ovt_core
        ovt_spectral
        ovt_separation
        ovt_unet_separator
        ovt_transcription
        ovt_cnn_transcriber
        ovt_notation
)

if(OVERTONE_BUILD_TESTS)
    add_executable(test_analysis tests/test_analysis.cpp)
    target_link_libraries(test_analysis PRIVATE ovt_analysis)
    if(OVERTONE_ONNXRUNTIME_DLL)
        add_custom_command(TARGET test_analysis POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "${OVERTONE_ONNXRUNTIME_DLL}"
                "$<TARGET_FILE_DIR:test_analysis>")
    endif()
    add_test(NAME analysis_unit_tests COMMAND test_analysis)
endif()

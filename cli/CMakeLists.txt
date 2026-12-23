add_executable(overtone src/main.cpp)

target_link_libraries(overtone PRIVATE
    ovt_core
    ovt_spectral
    ovt_ml
    ovt_recognition
    ovt_separation
    ovt_transcription
    ovt_notation
    ovt_unet_separator
    ovt_cnn_transcriber
    ovt_analysis
    ovt_terminal_viz
)

if(TARGET ovt_web_ui)
    target_link_libraries(overtone PRIVATE ovt_web_ui)
    target_compile_definitions(overtone PRIVATE
        OVT_BUILD_WEB=1
        OVT_STUDIO_ROOT="${CMAKE_SOURCE_DIR}"
    )
endif()

if(TARGET ovt_audio_capture)
    target_link_libraries(overtone PRIVATE ovt_audio_capture)
    target_compile_definitions(overtone PRIVATE OVT_USE_MINIAUDIO=1)
endif()

target_compile_definitions(overtone PRIVATE
    OVT_DEFAULT_UNET_MODEL="${CMAKE_SOURCE_DIR}/modules/unet_separator/models/unet_synth.ovtmlw"
    OVT_DEFAULT_CNN_MODEL="${CMAKE_SOURCE_DIR}/modules/cnn_transcriber/models/cqt_cnn_synth.ovtmlw"
)

if(OVERTONE_ONNXRUNTIME_DLL)
    add_custom_command(TARGET overtone POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${OVERTONE_ONNXRUNTIME_DLL}"
            "$<TARGET_FILE_DIR:overtone>"
        COMMENT "Copying onnxruntime.dll alongside overtone")
endif()
set(OVERTONE_DIRECTML_DLL "" CACHE FILEPATH "Optional DirectML.dll for ONNX Runtime DirectML")
if(WIN32 AND OVERTONE_DIRECTML_DLL)
    add_custom_command(TARGET overtone POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${OVERTONE_DIRECTML_DLL}" "$<TARGET_FILE_DIR:overtone>"
        COMMENT "Copying DirectML.dll alongside overtone")
endif()
if(OVERTONE_BUILD_TESTS)
    add_executable(test_pipeline tests/test_pipeline.cpp)
    target_link_libraries(test_pipeline PRIVATE
        ovt_core
        ovt_spectral
        ovt_ml
        ovt_recognition
        ovt_separation
        ovt_transcription
        ovt_notation
        ovt_unet_separator
        ovt_cnn_transcriber
        ovt_analysis
        ovt_terminal_viz
    )
    target_compile_definitions(test_pipeline PRIVATE
        OVT_DEFAULT_UNET_MODEL="${CMAKE_SOURCE_DIR}/modules/unet_separator/models/unet_synth.ovtmlw"
        OVT_DEFAULT_CNN_MODEL="${CMAKE_SOURCE_DIR}/modules/cnn_transcriber/models/cqt_cnn_synth.ovtmlw"
    )
    if(OVERTONE_ONNXRUNTIME_DLL)
        add_custom_command(TARGET test_pipeline POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "${OVERTONE_ONNXRUNTIME_DLL}"
                "$<TARGET_FILE_DIR:test_pipeline>"
            COMMENT "Copying onnxruntime.dll alongside test_pipeline")
    endif()
    add_test(NAME pipeline_integration_tests COMMAND test_pipeline)
endif()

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
)

target_compile_definitions(overtone PRIVATE
    OVT_DEFAULT_UNET_MODEL="${CMAKE_SOURCE_DIR}/modules/unet_separator/models/unet_synth.ovtmlw"
    OVT_DEFAULT_CNN_MODEL="${CMAKE_SOURCE_DIR}/modules/cnn_transcriber/models/cqt_cnn_synth.ovtmlw"
)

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
    )
    target_compile_definitions(test_pipeline PRIVATE
        OVT_DEFAULT_UNET_MODEL="${CMAKE_SOURCE_DIR}/modules/unet_separator/models/unet_synth.ovtmlw"
        OVT_DEFAULT_CNN_MODEL="${CMAKE_SOURCE_DIR}/modules/cnn_transcriber/models/cqt_cnn_synth.ovtmlw"
    )
    add_test(NAME pipeline_integration_tests COMMAND test_pipeline)
endif()

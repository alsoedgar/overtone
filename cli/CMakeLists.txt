add_executable(musicnoteai src/main.cpp)

target_link_libraries(musicnoteai PRIVATE
    mna_core
    mna_spectral
    mna_ml
    mna_recognition
    mna_separation
    mna_transcription
    mna_notation
    mna_unet_separator
    mna_cnn_transcriber
)

target_compile_definitions(musicnoteai PRIVATE
    MNA_DEFAULT_UNET_MODEL="${CMAKE_SOURCE_DIR}/modules/unet_separator/models/unet_synth.mnamlw"
    MNA_DEFAULT_CNN_MODEL="${CMAKE_SOURCE_DIR}/modules/cnn_transcriber/models/cqt_cnn_synth.mnamlw"
)

if(MUSICNOTEAI_BUILD_TESTS)
    add_executable(test_pipeline tests/test_pipeline.cpp)
    target_link_libraries(test_pipeline PRIVATE
        mna_core
        mna_spectral
        mna_ml
        mna_recognition
        mna_separation
        mna_transcription
        mna_notation
        mna_unet_separator
        mna_cnn_transcriber
    )
    target_compile_definitions(test_pipeline PRIVATE
        MNA_DEFAULT_UNET_MODEL="${CMAKE_SOURCE_DIR}/modules/unet_separator/models/unet_synth.mnamlw"
        MNA_DEFAULT_CNN_MODEL="${CMAKE_SOURCE_DIR}/modules/cnn_transcriber/models/cqt_cnn_synth.mnamlw"
    )
    add_test(NAME pipeline_integration_tests COMMAND test_pipeline)
endif()

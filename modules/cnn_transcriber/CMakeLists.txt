add_library(mna_cnn_transcriber STATIC
    src/cqt_cnn.cpp
    src/dataset.cpp
)

target_include_directories(mna_cnn_transcriber
    PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src"
)

target_link_libraries(mna_cnn_transcriber
    PUBLIC
        mna_core
        mna_spectral
        mna_ml
)

add_executable(train_cqt_cnn
    src/train_cqt_cnn.cpp
)

target_include_directories(train_cqt_cnn
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src"
)

target_link_libraries(train_cqt_cnn
    PRIVATE
        mna_cnn_transcriber
)

if(MUSICNOTEAI_BUILD_TESTS)
    add_executable(test_cnn_transcriber
        tests/test_cnn_transcriber.cpp
    )

    target_include_directories(test_cnn_transcriber
        PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/src"
    )

    target_link_libraries(test_cnn_transcriber
        PRIVATE
            mna_cnn_transcriber
    )

    target_compile_definitions(test_cnn_transcriber
        PRIVATE
            MNA_CNN_MODELS_DIR="${CMAKE_CURRENT_SOURCE_DIR}/models"
    )

    add_test(NAME cnn_transcriber_unit_tests COMMAND test_cnn_transcriber)
endif()

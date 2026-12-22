add_library(ovt_cnn_transcriber STATIC
    src/cqt_cnn.cpp
    src/dataset.cpp
)

target_include_directories(ovt_cnn_transcriber
    PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src"
)

target_link_libraries(ovt_cnn_transcriber
    PUBLIC
        ovt_core
        ovt_spectral
        ovt_ml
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
        ovt_cnn_transcriber
)

if(OVERTONE_BUILD_TESTS)
    add_executable(test_cnn_transcriber
        tests/test_cnn_transcriber.cpp
    )

    target_include_directories(test_cnn_transcriber
        PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/src"
    )

    target_link_libraries(test_cnn_transcriber
        PRIVATE
            ovt_cnn_transcriber
    )

    target_compile_definitions(test_cnn_transcriber
        PRIVATE
            OVT_CNN_MODELS_DIR="${CMAKE_CURRENT_SOURCE_DIR}/models"
    )

    add_test(NAME cnn_transcriber_unit_tests COMMAND test_cnn_transcriber)
endif()

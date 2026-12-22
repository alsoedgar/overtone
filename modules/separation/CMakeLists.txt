add_library(mna_separation STATIC
    src/hpss_separator.cpp
    src/onnx_demucs_separator.cpp
)

target_include_directories(mna_separation
    PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
)

target_link_libraries(mna_separation
    PUBLIC
        mna_core
)

if(TARGET mna_onnxruntime)
    target_link_libraries(mna_separation PUBLIC mna_onnxruntime)
endif()

if(MUSICNOTEAI_BUILD_TESTS)
    add_executable(test_separation tests/test_separation.cpp)
    target_link_libraries(test_separation PRIVATE mna_separation)
    add_test(NAME separation_unit_tests COMMAND test_separation)
endif()

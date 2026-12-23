add_library(ovt_core STATIC
    src/types.cpp
    src/wav.cpp
    src/dsp.cpp
    src/synth.cpp
    src/audio_io.cpp
    src/audio_stream.cpp
    src/process.cpp
    src/tool_discovery.cpp
)

target_include_directories(ovt_core
    PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
)

if(OVERTONE_BUILD_TESTS)
    add_executable(test_core tests/test_core.cpp)
    target_link_libraries(test_core PRIVATE ovt_core)
    add_test(NAME core_unit_tests COMMAND test_core)

    # Exercise failover on hosts without ORT, drivers or an accelerator.
    add_executable(test_onnx_ep tests/test_onnx_ep.cpp)
    target_link_libraries(test_onnx_ep PRIVATE ovt_core)
    add_test(NAME onnx_provider_regression_tests COMMAND test_onnx_ep)
endif()

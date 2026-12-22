add_library(mna_core STATIC
    src/types.cpp
    src/wav.cpp
    src/dsp.cpp
    src/synth.cpp
)

target_include_directories(mna_core
    PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
)

if(MUSICNOTEAI_BUILD_TESTS)
    add_executable(test_core tests/test_core.cpp)
    target_link_libraries(test_core PRIVATE mna_core)
    add_test(NAME core_unit_tests COMMAND test_core)
endif()

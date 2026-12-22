add_library(ovt_notation STATIC
    src/beat_tracker.cpp
    src/key_estimator.cpp
    src/chord_estimator.cpp
    src/quantizer.cpp
    src/tab_solver.cpp
    src/musicxml_writer.cpp
    src/ascii_tab.cpp
)

target_include_directories(ovt_notation
    PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
)

target_link_libraries(ovt_notation
    PUBLIC
        ovt_core
)

if(OVERTONE_BUILD_TESTS)
    add_executable(test_notation tests/test_notation.cpp)
    target_link_libraries(test_notation PRIVATE ovt_notation)
    add_test(NAME notation_unit_tests COMMAND test_notation)
endif()

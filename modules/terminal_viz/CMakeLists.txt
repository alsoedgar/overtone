add_library(ovt_terminal_viz STATIC
    src/terminal_platform.cpp
    src/renderer.cpp
)

target_include_directories(ovt_terminal_viz
    PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
)

target_link_libraries(ovt_terminal_viz
    PUBLIC
        ovt_analysis
)

if(OVERTONE_BUILD_TESTS)
    add_executable(test_terminal_viz tests/test_terminal_viz.cpp)
    target_link_libraries(test_terminal_viz PRIVATE ovt_terminal_viz)
    add_test(NAME terminal_viz_unit_tests COMMAND test_terminal_viz)
endif()

add_library(ovt_web_ui STATIC
    src/socket_platform.cpp
    src/json_parser.cpp
    src/url_guard.cpp
    src/http_server.cpp
)

target_include_directories(ovt_web_ui
    PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src"
)

target_link_libraries(ovt_web_ui
    PUBLIC
        ovt_analysis
)

if(WIN32)
    target_link_libraries(ovt_web_ui PUBLIC ws2_32)
elseif(UNIX AND NOT APPLE)
    find_package(Threads REQUIRED)
    target_link_libraries(ovt_web_ui PUBLIC Threads::Threads)
endif()

if(OVERTONE_BUILD_TESTS)
    add_executable(test_web_ui tests/test_web_ui.cpp)
    target_link_libraries(test_web_ui PRIVATE ovt_web_ui)
    if(OVERTONE_ONNXRUNTIME_DLL)
        add_custom_command(TARGET test_web_ui POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "${OVERTONE_ONNXRUNTIME_DLL}"
                "$<TARGET_FILE_DIR:test_web_ui>")
    endif()
    add_test(NAME web_ui_unit_tests COMMAND test_web_ui)
endif()

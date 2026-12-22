add_library(ovt_recognition STATIC
    src/fingerprint.cpp
    src/database.cpp
)

target_include_directories(ovt_recognition
    PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
)

target_link_libraries(ovt_recognition
    PUBLIC
        ovt_core
)

if(OVERTONE_BUILD_TESTS)
    add_executable(test_recognition tests/test_recognition.cpp)
    target_link_libraries(test_recognition PRIVATE ovt_recognition)
    add_test(NAME recognition_unit_tests COMMAND test_recognition)
endif()

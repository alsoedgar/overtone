add_library(mna_recognition STATIC
    src/fingerprint.cpp
    src/database.cpp
)

target_include_directories(mna_recognition
    PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
)

target_link_libraries(mna_recognition
    PUBLIC
        mna_core
)

if(MUSICNOTEAI_BUILD_TESTS)
    add_executable(test_recognition tests/test_recognition.cpp)
    target_link_libraries(test_recognition PRIVATE mna_recognition)
    add_test(NAME recognition_unit_tests COMMAND test_recognition)
endif()

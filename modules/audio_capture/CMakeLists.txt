add_library(ovt_audio_capture STATIC
    src/miniaudio_impl.cpp
    src/capture_device.cpp
)

target_include_directories(ovt_audio_capture
    PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include"
    PRIVATE "${CMAKE_SOURCE_DIR}/third_party/miniaudio"
)

target_link_libraries(ovt_audio_capture PUBLIC ovt_core)
target_compile_definitions(ovt_audio_capture PRIVATE
    MA_NO_ENCODING
    MA_NO_DECODING
    MA_NO_RESOURCE_MANAGER
    MA_NO_ENGINE
    MA_NO_GENERATION
)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    set_source_files_properties(src/miniaudio_impl.cpp PROPERTIES
        COMPILE_OPTIONS "-w"
    )
endif()

if(WIN32)
    target_link_libraries(ovt_audio_capture PRIVATE ole32 user32 gdi32)
elseif(UNIX AND NOT APPLE)
    find_package(Threads REQUIRED)
    target_link_libraries(ovt_audio_capture PRIVATE Threads::Threads dl m)
endif()

if(OVERTONE_BUILD_TESTS)
    add_executable(test_audio_capture tests/test_audio_capture.cpp)
    target_link_libraries(test_audio_capture PRIVATE ovt_audio_capture)
    add_test(NAME audio_capture_unit_tests COMMAND test_audio_capture)
endif()

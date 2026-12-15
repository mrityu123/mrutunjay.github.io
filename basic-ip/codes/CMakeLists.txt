cmake_minimum_required(VERSION 3.16)

project(basic-ip-codes LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenCV REQUIRED)

add_executable(basic-filtering
    basic_filtering.cpp
)

target_link_libraries(basic-filtering
    PRIVATE
    ${OpenCV_LIBS}
)

target_include_directories(basic-filtering PRIVATE
    ${OpenCV_INCLUDE_DIRS}
    ${CMAKE_CURRENT_SOURCE_DIR}
)

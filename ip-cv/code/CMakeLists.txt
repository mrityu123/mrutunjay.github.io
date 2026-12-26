cmake_minimum_required(VERSION 3.16)

project(basic-ip-codes LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenCV REQUIRED)

add_executable(basic-filtering basic_filtering.cpp)
add_executable(edge-detect edge_detector.cpp)
add_executable(hcd hcd.cpp)

foreach(target basic-filtering edge-detect hcd)
    target_link_libraries(${target} PRIVATE ${OpenCV_LIBS})
    target_include_directories(${target} PRIVATE
        ${OpenCV_INCLUDE_DIRS}
        ${CMAKE_CURRENT_SOURCE_DIR}
    )
endforeach()

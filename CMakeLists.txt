cmake_minimum_required(VERSION 3.28)
project(vslam LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 26)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

set(CXX_IMPLICIT_INCLUDES ${CMAKE_CXX_IMPLICIT_INCLUDE_DIRECTORIES})
list(FILTER CXX_IMPLICIT_INCLUDES EXCLUDE REGEX "lib/gcc/")
set(CMAKE_CXX_STANDARD_INCLUDE_DIRECTORIES ${CXX_IMPLICIT_INCLUDES})

file(GLOB_RECURSE SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/*.cpp")

find_package(OpenCV REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(imgui REQUIRED)
find_package(glfw3 REQUIRED)
find_package(OpenGL REQUIRED)
find_package(yaml-cpp REQUIRED)
find_package(onnxruntime REQUIRED)
find_package(mp-units REQUIRED)

add_executable(${PROJECT_NAME} ${SOURCES})
target_include_directories(${PROJECT_NAME} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_link_libraries(${PROJECT_NAME} PRIVATE
    ${OpenCV_LIBS}
    Eigen3::Eigen
    imgui::imgui
    glfw
    OpenGL::GL
    yaml-cpp::yaml-cpp
    onnxruntime::onnxruntime
    mp-units::mp-units
)

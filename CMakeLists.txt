cmake_minimum_required(VERSION 3.28)
project(vslam LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 26)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE RelWithDebInfo CACHE STRING "Choose the type of build." FORCE)
endif()

set(CXX_IMPLICIT_INCLUDES ${CMAKE_CXX_IMPLICIT_INCLUDE_DIRECTORIES})
list(FILTER CXX_IMPLICIT_INCLUDES EXCLUDE REGEX "lib/gcc/")
set(CMAKE_CXX_STANDARD_INCLUDE_DIRECTORIES ${CXX_IMPLICIT_INCLUDES})

find_package(OpenCV REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(imgui REQUIRED)
find_package(glfw3 REQUIRED)
find_package(OpenGL REQUIRED)
find_package(yaml-cpp REQUIRED)
find_package(onnxruntime REQUIRED)
find_package(mp-units REQUIRED)

file(GLOB_RECURSE CORE_SOURCES CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/src/geometry/*.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/perception/*.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/mapping/*.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/tracking/*.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/odometry/*.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/slam/*.cpp"
)
file(GLOB_RECURSE UI_SOURCES CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/src/ui/*.cpp"
)

add_library(vslam_core STATIC ${CORE_SOURCES})
target_include_directories(vslam_core PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_compile_options(vslam_core PRIVATE -Wall -Wextra -Wpedantic -Wconversion)
target_link_libraries(vslam_core PUBLIC
    ${OpenCV_LIBS}
    Eigen3::Eigen
    yaml-cpp::yaml-cpp
    onnxruntime::onnxruntime
    mp-units::mp-units
)

add_executable(${PROJECT_NAME}
    "${CMAKE_CURRENT_SOURCE_DIR}/src/main.cpp"
    ${UI_SOURCES}
)
target_include_directories(${PROJECT_NAME} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_compile_options(${PROJECT_NAME} PRIVATE -Wall -Wextra -Wpedantic -Wconversion)
target_link_libraries(${PROJECT_NAME} PRIVATE
    vslam_core
    imgui::imgui
    glfw
    OpenGL::GL
)

add_executable(roi_generator
    "${CMAKE_CURRENT_SOURCE_DIR}/tools/roi_generator/main.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/ui/gl_helpers.cpp"
)
target_include_directories(roi_generator PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_compile_options(roi_generator PRIVATE -Wall -Wextra -Wpedantic -Wconversion)
target_link_libraries(roi_generator PRIVATE
    ${OpenCV_LIBS}
    imgui::imgui
    glfw
    OpenGL::GL
)

add_executable(camera_calibrator
    "${CMAKE_CURRENT_SOURCE_DIR}/tools/camera_calibrator/main.cpp"
)
target_include_directories(camera_calibrator PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_compile_options(camera_calibrator PRIVATE -Wall -Wextra -Wpedantic -Wconversion)
target_link_libraries(camera_calibrator PRIVATE vslam_core)

enable_testing()
add_executable(cone_tracker_test
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/cone_tracker_test.cpp"
)
target_include_directories(cone_tracker_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_compile_options(cone_tracker_test PRIVATE -Wall -Wextra -Wpedantic -Wconversion)
target_link_libraries(cone_tracker_test PRIVATE vslam_core)
add_test(
    NAME cone_tracker_test
    COMMAND cone_tracker_test
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
)

add_executable(monocular_odometry_test
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/monocular_odometry_test.cpp"
)
target_include_directories(monocular_odometry_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_compile_options(monocular_odometry_test PRIVATE -Wall -Wextra -Wpedantic -Wconversion)
target_link_libraries(monocular_odometry_test PRIVATE vslam_core)
add_test(
    NAME monocular_odometry_test
    COMMAND monocular_odometry_test
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
)

add_executable(global_cone_map_test
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/global_cone_map_test.cpp"
)
target_include_directories(global_cone_map_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_compile_options(global_cone_map_test PRIVATE -Wall -Wextra -Wpedantic -Wconversion)
target_link_libraries(global_cone_map_test PRIVATE vslam_core)
add_test(
    NAME global_cone_map_test
    COMMAND global_cone_map_test
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
)

add_executable(factor_graph_slam_test
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/factor_graph_slam_test.cpp"
)
target_include_directories(factor_graph_slam_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_compile_options(factor_graph_slam_test PRIVATE -Wall -Wextra -Wpedantic -Wconversion)
target_link_libraries(factor_graph_slam_test PRIVATE vslam_core)
add_test(
    NAME factor_graph_slam_test
    COMMAND factor_graph_slam_test
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
)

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

set(VSLAM_WARN_FLAGS -Wall -Wextra -Wpedantic -Wconversion)

# 0. Pure domain utilities, strong IDs, quantities, and OpenCV-free cone types.
add_library(vslam_utils STATIC
    "${CMAKE_CURRENT_SOURCE_DIR}/src/utils/cone_types.cpp"
)
target_include_directories(vslam_utils PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_compile_options(vslam_utils PRIVATE ${VSLAM_WARN_FLAGS})
target_link_libraries(vslam_utils PUBLIC
    Eigen3::Eigen
    mp-units::mp-units
)

# 1. Pure geometric primitives and coordinate transforms (Eigen + mp-units only).
add_library(vslam_geometry STATIC
    "${CMAKE_CURRENT_SOURCE_DIR}/src/geometry/camera_transform.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/geometry/covariance.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/geometry/kabsch.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/geometry/se2.cpp"
)
target_include_directories(vslam_geometry PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_compile_options(vslam_geometry PRIVATE ${VSLAM_WARN_FLAGS})
target_link_libraries(vslam_geometry PUBLIC
    vslam_utils
)

# 2. Pure generic factor-graph SLAM solver (strictly independent of OpenCV, perception, UI, and frontend).
add_library(vslam_slam STATIC
    "${CMAKE_CURRENT_SOURCE_DIR}/src/slam/factor_graph.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/slam/factors.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/slam/jacobian_checker.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/slam/marginal_covariance.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/slam/optimizer.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/slam/robust_loss.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/slam/state.cpp"
)
target_include_directories(vslam_slam PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_compile_options(vslam_slam PRIVATE ${VSLAM_WARN_FLAGS})
target_link_libraries(vslam_slam PUBLIC
    vslam_geometry
)

# 3. Frontend perception, tracking, odometry, mapping, and estimator orchestration.
add_library(vslam_core STATIC
    "${CMAKE_CURRENT_SOURCE_DIR}/src/estimator/slam_backend.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/estimator/slam_problem_builder.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/loop_closure/loop_closer.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/mapping/global_cone_map.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/mapping/landmark_existence.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/mapping/local_cone_mapper.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/odometry/monocular_odometry.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/odometry/se2_registration.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/perception/classic_cone_detector.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/perception/cone_detector.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/perception/roi_mask.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/perception/yolo_cone_detector.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/tracking/cone_tracker.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/tracking/hungarian.cpp"
)
target_include_directories(vslam_core PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_compile_options(vslam_core PRIVATE ${VSLAM_WARN_FLAGS})
target_link_libraries(vslam_core PUBLIC
    vslam_geometry
    vslam_slam
    ${OpenCV_LIBS}
    yaml-cpp::yaml-cpp
    onnxruntime::onnxruntime
)

# 4. Track reconstruction, Delaunay triangulation, and spline path planning.
add_library(vslam_planning STATIC
    "${CMAKE_CURRENT_SOURCE_DIR}/src/planning/boundary_classifier.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/planning/boundary_corridor.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/planning/centerline_search.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/planning/cubic_spline.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/planning/delaunay.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/planning/track_reconstructor.cpp"
)
target_include_directories(vslam_planning PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_compile_options(vslam_planning PRIVATE ${VSLAM_WARN_FLAGS})
target_link_libraries(vslam_planning PUBLIC
    vslam_core
)

# 5. Unified top-level YAML system configuration loader.
add_library(vslam_config STATIC
    "${CMAKE_CURRENT_SOURCE_DIR}/src/config/system_config.cpp"
)
target_include_directories(vslam_config PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_compile_options(vslam_config PRIVATE ${VSLAM_WARN_FLAGS})
target_link_libraries(vslam_config PUBLIC
    vslam_planning
    yaml-cpp::yaml-cpp
)

add_executable(${PROJECT_NAME}
    "${CMAKE_CURRENT_SOURCE_DIR}/src/main.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/ui/camera_overlay_panel.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/ui/gl_helpers.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/ui/global_map_panel.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/ui/local_map_panel.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/ui/map_canvas.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/ui/perspective_3d.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/ui/track_3d_panel.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/ui/tracking_overlay.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/ui/viewer.cpp"
)
target_include_directories(${PROJECT_NAME} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_compile_options(${PROJECT_NAME} PRIVATE ${VSLAM_WARN_FLAGS})
target_link_libraries(${PROJECT_NAME} PRIVATE
    vslam_config
    imgui::imgui
    glfw
    OpenGL::GL
)

add_executable(roi_generator
    "${CMAKE_CURRENT_SOURCE_DIR}/tools/roi_generator/main.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/ui/gl_helpers.cpp"
)
target_include_directories(roi_generator PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_compile_options(roi_generator PRIVATE ${VSLAM_WARN_FLAGS})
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
target_compile_options(camera_calibrator PRIVATE ${VSLAM_WARN_FLAGS})
target_link_libraries(camera_calibrator PRIVATE vslam_core)

enable_testing()
add_executable(geometry_frames_test
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/geometry_frames_test.cpp"
)
target_include_directories(geometry_frames_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_compile_options(geometry_frames_test PRIVATE ${VSLAM_WARN_FLAGS})
target_link_libraries(geometry_frames_test PRIVATE vslam_geometry)
add_test(
    NAME geometry_frames_test
    COMMAND geometry_frames_test
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
)

add_executable(perception_local_mapper_test
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/perception_local_mapper_test.cpp"
)
target_include_directories(perception_local_mapper_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_compile_options(perception_local_mapper_test PRIVATE ${VSLAM_WARN_FLAGS})
target_link_libraries(perception_local_mapper_test PRIVATE vslam_core)
add_test(
    NAME perception_local_mapper_test
    COMMAND perception_local_mapper_test
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
)

add_executable(cone_tracker_test
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/cone_tracker_test.cpp"
)
target_include_directories(cone_tracker_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_compile_options(cone_tracker_test PRIVATE ${VSLAM_WARN_FLAGS})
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
target_compile_options(monocular_odometry_test PRIVATE ${VSLAM_WARN_FLAGS})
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
target_compile_options(global_cone_map_test PRIVATE ${VSLAM_WARN_FLAGS})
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
target_compile_options(factor_graph_slam_test PRIVATE ${VSLAM_WARN_FLAGS})
target_link_libraries(factor_graph_slam_test PRIVATE vslam_core)
add_test(
    NAME factor_graph_slam_test
    COMMAND factor_graph_slam_test
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
)

add_executable(loop_closure_test
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/loop_closure_test.cpp"
)
target_include_directories(loop_closure_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_compile_options(loop_closure_test PRIVATE ${VSLAM_WARN_FLAGS})
target_link_libraries(loop_closure_test PRIVATE vslam_planning)
add_test(
    NAME loop_closure_test
    COMMAND loop_closure_test
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
)

add_executable(track_reconstruction_test
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/track_reconstruction_test.cpp"
)
target_include_directories(track_reconstruction_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_compile_options(track_reconstruction_test PRIVATE ${VSLAM_WARN_FLAGS})
target_link_libraries(track_reconstruction_test PRIVATE vslam_planning)
add_test(
    NAME track_reconstruction_test
    COMMAND track_reconstruction_test
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
)

add_executable(perspective_3d_test
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/perspective_3d_test.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/ui/perspective_3d.cpp"
)
target_include_directories(perspective_3d_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_compile_options(perspective_3d_test PRIVATE ${VSLAM_WARN_FLAGS})
target_link_libraries(perspective_3d_test PRIVATE
    vslam_planning
    imgui::imgui
)
add_test(
    NAME perspective_3d_test
    COMMAND perspective_3d_test
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
)

add_executable(landmark_existence_test
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/landmark_existence_test.cpp"
)
target_include_directories(landmark_existence_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_compile_options(landmark_existence_test PRIVATE ${VSLAM_WARN_FLAGS})
target_link_libraries(landmark_existence_test PRIVATE vslam_core)
add_test(
    NAME landmark_existence_test
    COMMAND landmark_existence_test
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
)

add_executable(system_config_test
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/system_config_test.cpp"
)
target_include_directories(system_config_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_compile_options(system_config_test PRIVATE ${VSLAM_WARN_FLAGS})
target_link_libraries(system_config_test PRIVATE vslam_config)
add_test(
    NAME system_config_test
    COMMAND system_config_test
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
)

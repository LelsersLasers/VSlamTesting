cmake_minimum_required(VERSION 3.28)
project(vslam LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 26)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE RelWithDebInfo CACHE STRING "Choose the type of build." FORCE)
endif()

# Workaround for Nix/clangd implicit GCC system include ordering.
set(CXX_IMPLICIT_INCLUDES ${CMAKE_CXX_IMPLICIT_INCLUDE_DIRECTORIES})
list(FILTER CXX_IMPLICIT_INCLUDES EXCLUDE REGEX "lib/gcc/")
set(CMAKE_CXX_STANDARD_INCLUDE_DIRECTORIES ${CXX_IMPLICIT_INCLUDES})

find_package(OpenCV REQUIRED COMPONENTS core imgproc videoio)
find_package(Eigen3 REQUIRED)
find_package(imgui REQUIRED)
find_package(glfw3 REQUIRED)
find_package(OpenGL REQUIRED)
find_package(yaml-cpp REQUIRED)
find_package(onnxruntime REQUIRED)
find_package(mp-units REQUIRED)

set(VSLAM_WARN_FLAGS -Wall -Wextra -Wpedantic -Wconversion)

# 0. Pure domain utilities, strong IDs, SI quantities, and OpenCV-free cone types.
add_library(vslam_utils STATIC
    "${CMAKE_CURRENT_SOURCE_DIR}/src/utils/cone_types.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/utils/latency_stats.cpp"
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

# 2. Pure camera calibration and monocular ground-plane projector (strictly OpenCV/YAML-free).
add_library(vslam_camera STATIC
    "${CMAKE_CURRENT_SOURCE_DIR}/src/camera/camera_calibration.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/camera/ground_projector.cpp"
)
target_include_directories(vslam_camera PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_compile_options(vslam_camera PRIVATE ${VSLAM_WARN_FLAGS})
target_link_libraries(vslam_camera PUBLIC
    vslam_geometry
)

# 3. 2D perception: ROI masking and YOLO ONNX cone detector (ONNX Runtime hidden via Pimpl).
add_library(vslam_perception STATIC
    "${CMAKE_CURRENT_SOURCE_DIR}/src/perception/roi_mask.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/perception/yolo_cone_detector.cpp"
)
target_include_directories(vslam_perception PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_compile_options(vslam_perception PRIVATE ${VSLAM_WARN_FLAGS})
target_link_libraries(vslam_perception
    PUBLIC
        vslam_camera
        opencv_core
    PRIVATE
        opencv_imgproc
        onnxruntime::onnxruntime
)

# 4. Per-dataset camera & ROI YAML configuration loader.
add_library(vslam_camera_config STATIC
    "${CMAKE_CURRENT_SOURCE_DIR}/src/config/camera_config_io.cpp"
)
target_include_directories(vslam_camera_config PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_compile_options(vslam_camera_config PRIVATE ${VSLAM_WARN_FLAGS})
target_link_libraries(vslam_camera_config PUBLIC
    vslam_perception
    yaml-cpp::yaml-cpp
)

# 5. Temporal cone tracking & gated Hungarian association (strictly OpenCV/YAML/ONNX-free).
add_library(vslam_tracking STATIC
    "${CMAKE_CURRENT_SOURCE_DIR}/src/tracking/cone_tracker.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/tracking/gated_association.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/tracking/hungarian.cpp"
)
target_include_directories(vslam_tracking PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_compile_options(vslam_tracking PRIVATE ${VSLAM_WARN_FLAGS})
target_link_libraries(vslam_tracking PUBLIC
    vslam_camera
)

# 6. Monocular SE(2) relative pose registration and visual odometry (strictly OpenCV/YAML/ONNX-free).
add_library(vslam_odometry STATIC
    "${CMAKE_CURRENT_SOURCE_DIR}/src/odometry/monocular_odometry.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/odometry/se2_correspondence.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/odometry/se2_refinement.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/odometry/se2_registration.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/odometry/se2_solvers.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/odometry/velocity_filter.cpp"
)
target_include_directories(vslam_odometry PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_compile_options(vslam_odometry PRIVATE ${VSLAM_WARN_FLAGS})
target_link_libraries(vslam_odometry PUBLIC
    vslam_tracking
)

# 7. Pure generic factor-graph SLAM solver (strictly independent of OpenCV, perception, UI, and frontend).
add_library(vslam_slam STATIC
    "${CMAKE_CURRENT_SOURCE_DIR}/src/slam/factor_graph.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/slam/factors.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/slam/jacobian_checker.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/slam/marginal_covariance.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/slam/motion_factors.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/slam/optimizer.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/slam/robust_loss.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/slam/state.cpp"
)
target_include_directories(vslam_slam PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_compile_options(vslam_slam PRIVATE ${VSLAM_WARN_FLAGS})
target_link_libraries(vslam_slam PUBLIC
    vslam_geometry
)

# 8. Persistent global cone mapping & Bayesian landmark existence (strictly independent of loop_closure).
add_library(vslam_mapping STATIC
    "${CMAKE_CURRENT_SOURCE_DIR}/src/mapping/global_cone_map.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/mapping/landmark_association.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/mapping/landmark_existence.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/mapping/landmark_fusion.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/mapping/landmark_types.cpp"
)
target_include_directories(vslam_mapping PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_compile_options(vslam_mapping PRIVATE ${VSLAM_WARN_FLAGS})
target_link_libraries(vslam_mapping PUBLIC
    vslam_odometry
    vslam_perception
)

# 9. Constellation loop closure, multi-pass track-lock alignment, global relocalization, and lap tracking.
add_library(vslam_loop_closure STATIC
    "${CMAKE_CURRENT_SOURCE_DIR}/src/loop_closure/constellation_matcher.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/loop_closure/global_relocalizer.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/loop_closure/lap_tracker.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/loop_closure/loop_closer.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/loop_closure/track_lock_aligner.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/loop_closure/tracking_loss_relocalizer.cpp"
)
target_include_directories(vslam_loop_closure PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_compile_options(vslam_loop_closure PRIVATE ${VSLAM_WARN_FLAGS})
target_link_libraries(vslam_loop_closure PUBLIC
    vslam_mapping
)

# 10. Estimator backend bridging map/trajectory/loop-closure into the factor-graph SLAM solver.
add_library(vslam_estimator STATIC
    "${CMAKE_CURRENT_SOURCE_DIR}/src/estimator/active_window_selector.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/estimator/closure_correction_tracker.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/estimator/kinematic_synchronizer.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/estimator/observation_factor_policy.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/estimator/relocalization_bridge.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/estimator/slam_backend.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/estimator/slam_problem_builder.cpp"
)
target_include_directories(vslam_estimator PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_compile_options(vslam_estimator PRIVATE ${VSLAM_WARN_FLAGS})
target_link_libraries(vslam_estimator PUBLIC
    vslam_loop_closure
    vslam_slam
)

# 11. Pure geometric track reconstruction, Delaunay triangulation, and spline path planning
#     (strictly independent of OpenCV, ONNX, perception, tracking, odometry, mapping, loop_closure, and SLAM).
add_library(vslam_planning STATIC
    "${CMAKE_CURRENT_SOURCE_DIR}/src/planning/boundary_classifier.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/planning/boundary_corridor.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/planning/boundary_corridor_fitter.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/planning/centerline_scorer.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/planning/centerline_search.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/planning/cross_track_gates.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/planning/cubic_spline.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/planning/delaunay.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/planning/track_reconstructor.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/planning/waypoint_refiner.cpp"
)
target_include_directories(vslam_planning PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_compile_options(vslam_planning PRIVATE ${VSLAM_WARN_FLAGS})
target_link_libraries(vslam_planning PUBLIC
    vslam_geometry
)

# 12. End-to-end online VSLAM pipeline coordinator, planning adapter, and UI snapshot builder.
add_library(vslam_pipeline STATIC
    "${CMAKE_CURRENT_SOURCE_DIR}/src/pipeline/latency_monitor.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/pipeline/planning_adapter.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/pipeline/snapshot_builder.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/pipeline/tracking_overlay.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/pipeline/vslam_pipeline.cpp"
)
target_include_directories(vslam_pipeline PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_compile_options(vslam_pipeline PRIVATE ${VSLAM_WARN_FLAGS})
target_link_libraries(vslam_pipeline
    PUBLIC
        vslam_estimator
        vslam_planning
    PRIVATE
        opencv_imgproc
)

# 13. Unified top-level YAML system configuration loader.
add_library(vslam_config STATIC
    "${CMAKE_CURRENT_SOURCE_DIR}/src/config/frontend_config_io.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/config/mapping_config_io.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/config/perception_config_io.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/config/planning_config_io.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/config/slam_config_io.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/config/system_config.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/config/ui_config_io.cpp"
)
target_include_directories(vslam_config PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_compile_options(vslam_config PRIVATE ${VSLAM_WARN_FLAGS})
target_link_libraries(vslam_config PUBLIC
    vslam_camera_config
    vslam_estimator
    vslam_planning
    yaml-cpp::yaml-cpp
)

# 12. Shared OpenGL texture helper and ImGui dashboard panels.
add_library(vslam_gl STATIC
    "${CMAKE_CURRENT_SOURCE_DIR}/src/ui/gl_helpers.cpp"
)
target_include_directories(vslam_gl PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_compile_options(vslam_gl PRIVATE ${VSLAM_WARN_FLAGS})
target_link_libraries(vslam_gl PUBLIC
    opencv_core
    opencv_imgproc
    OpenGL::GL
)

# 14. Pure DTO-driven ImGui dashboard panels (strictly independent of perception, tracking,
#     odometry, mapping, loop_closure, SLAM, and planning).
add_library(vslam_ui STATIC
    "${CMAKE_CURRENT_SOURCE_DIR}/src/ui/camera_overlay_panel.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/ui/global_map_overlays.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/ui/global_map_panel.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/ui/ground_bev_projector.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/ui/latency_panel.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/ui/local_map_panel.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/ui/map_canvas.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/ui/perspective_viewport.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/ui/solid_3d_renderer.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/ui/track_3d_panel.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/ui/track_render_shared.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/ui/viewer.cpp"
)
target_include_directories(vslam_ui PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_compile_options(vslam_ui PRIVATE ${VSLAM_WARN_FLAGS})
target_link_libraries(vslam_ui PUBLIC
    vslam_camera
    vslam_gl
    imgui::imgui
    glfw
)

add_executable(${PROJECT_NAME}
    "${CMAKE_CURRENT_SOURCE_DIR}/src/main.cpp"
)
target_include_directories(${PROJECT_NAME} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_compile_options(${PROJECT_NAME} PRIVATE ${VSLAM_WARN_FLAGS})
target_link_libraries(${PROJECT_NAME} PRIVATE
    vslam_config
    vslam_pipeline
    vslam_ui
    opencv_videoio
)

add_executable(roi_generator
    "${CMAKE_CURRENT_SOURCE_DIR}/tools/roi_generator/main.cpp"
)
target_include_directories(roi_generator PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${CMAKE_CURRENT_SOURCE_DIR}/tools"
)
target_compile_options(roi_generator PRIVATE ${VSLAM_WARN_FLAGS})
target_link_libraries(roi_generator PRIVATE
    vslam_gl
    opencv_videoio
    imgui::imgui
    glfw
)

add_executable(camera_calibrator
    "${CMAKE_CURRENT_SOURCE_DIR}/tools/camera_calibrator/main.cpp"
)
target_include_directories(camera_calibrator PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${CMAKE_CURRENT_SOURCE_DIR}/tools"
)
target_compile_options(camera_calibrator PRIVATE ${VSLAM_WARN_FLAGS})
target_link_libraries(camera_calibrator PRIVATE
    vslam_perception
    opencv_videoio
)

enable_testing()

function(vslam_add_test TARGET_NAME LABEL SOURCE_FILE)
    add_executable(${TARGET_NAME} "${CMAKE_CURRENT_SOURCE_DIR}/${SOURCE_FILE}")
    target_include_directories(${TARGET_NAME} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_compile_options(${TARGET_NAME} PRIVATE ${VSLAM_WARN_FLAGS})
    target_link_libraries(${TARGET_NAME} PRIVATE ${ARGN})
    add_test(
        NAME ${TARGET_NAME}
        COMMAND ${TARGET_NAME}
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    )
    set_tests_properties(${TARGET_NAME} PROPERTIES LABELS "${LABEL}")
endfunction()

# Fast pure unit tests (`ctest -L unit`, < 1s total, strictly minimal library dependencies).
vslam_add_test(geometry_frames_test unit tests/geometry_frames_test.cpp
    vslam_geometry
)
vslam_add_test(perception_local_mapper_test unit tests/perception_local_mapper_test.cpp
    vslam_perception
)
vslam_add_test(planning_unit_test unit tests/planning_unit_test.cpp
    vslam_planning
)
vslam_add_test(perspective_3d_test unit tests/perspective_3d_test.cpp
    vslam_ui
)
vslam_add_test(landmark_existence_test unit tests/landmark_existence_test.cpp
    vslam_camera_config vslam_estimator
)
vslam_add_test(system_config_test unit tests/system_config_test.cpp
    vslam_config
)
vslam_add_test(latency_monitor_test unit tests/latency_monitor_test.cpp
    vslam_pipeline
)
vslam_add_test(tracking_recovery_test unit tests/tracking_recovery_test.cpp
    vslam_camera_config vslam_pipeline
)

# Full video E2E and subsystem integration tests (`ctest -L video_e2e`).
vslam_add_test(cone_tracker_test video_e2e tests/cone_tracker_test.cpp
    vslam_camera_config vslam_tracking opencv_videoio
)
vslam_add_test(monocular_odometry_test video_e2e tests/monocular_odometry_test.cpp
    vslam_camera_config vslam_pipeline opencv_videoio
)
vslam_add_test(global_cone_map_test video_e2e tests/global_cone_map_test.cpp
    vslam_camera_config vslam_pipeline opencv_videoio
)
vslam_add_test(factor_graph_slam_test video_e2e tests/factor_graph_slam_test.cpp
    vslam_camera_config vslam_pipeline opencv_videoio
)
vslam_add_test(loop_closure_test video_e2e tests/loop_closure_test.cpp
    vslam_camera_config vslam_pipeline opencv_videoio
)
vslam_add_test(track_reconstruction_test video_e2e tests/track_reconstruction_test.cpp
    vslam_camera_config vslam_pipeline opencv_videoio
)

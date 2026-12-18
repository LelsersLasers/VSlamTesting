#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <print>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <opencv2/videoio.hpp>
#include <yaml-cpp/yaml.h>

#include "camera/camera_calibration.hpp"
#include "camera/ground_projector.hpp"
#include "config/camera_config_io.hpp"
#include "config/system_config.hpp"
#include "estimator/slam_backend.hpp"
#include "mapping/global_cone_map.hpp"
#include "odometry/monocular_odometry.hpp"
#include "perception/classic_cone_detector.hpp"
#include "perception/cone_detector.hpp"
#include "perception/detection_projector.hpp"
#include "perception/roi_mask.hpp"
#include "perception/yolo_cone_detector.hpp"
#include "planning/track_reconstructor.hpp"
#include "tracking/cone_tracker.hpp"
#include "ui/slam_snapshot.hpp"
#include "ui/tracking_overlay.hpp"
#include "ui/viewer.hpp"
#include "ui/vision_snapshot.hpp"
#include "utils/quantities.hpp"

// Entrypoint running perception, local mapping, temporal tracking, monocular odometry, and factor-graph SLAM.
int main(int argc, char** argv) {
    // Parse optional CLI overrides:
    //   vslam [video_path] [camera_config_path] [system_config_path]
    //   or --config <system_config_path> anywhere on the command line.
    std::string system_config_path = "vslam_config.yaml";
    std::vector<std::string> positional_args;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--help" || arg == "-h") {
            std::println(
                "Usage: vslam [video_path] [camera_config_path] [system_config_path] [--config <path>]"
            );
            return 0;
        }
        if (arg == "--config") {
            if (i + 1 >= argc) {
                std::println(stderr, "Missing path argument after --config");
                return 1;
            }
            system_config_path = argv[++i];
        } else if (arg.starts_with("--")) {
            std::println(stderr, "Unknown CLI option: {}", arg);
            return 1;
        } else {
            positional_args.push_back(arg);
        }
    }
    if (positional_args.size() > 2) {
        system_config_path = positional_args[2];
    }

    // Load top-level system configuration YAML (strictly validated).
    config::SystemConfig sys_cfg;
    try {
        sys_cfg = config::load_system_config(system_config_path, config::ConfigLoadMode::Strict);
    } catch (const std::exception& ex) {
        std::println(
            stderr,
            "Failed to load system configuration ({}): {}",
            system_config_path,
            ex.what()
        );
        return 1;
    }

    const std::string video_path = !positional_args.empty()
        ? positional_args[0]
        : sys_cfg.runtime.default_video_path;
    const std::string config_path = (positional_args.size() > 1)
        ? positional_args[1]
        : sys_cfg.runtime.default_camera_config_path;

    // Parse per-dataset camera configuration YAML once for ROI masking and camera projection.
    YAML::Node config_root;
    perception::RoiConfig roi_config;
    camera::CameraCalibration camera_cal;
    std::array<std::unique_ptr<perception::IConeDetector>, 2> detectors;
    try {
        config_root = YAML::LoadFile(config_path);
        roi_config = config::load_roi_config(config_root);
        camera_cal = config::load_camera_calibration(config_root);
        detectors = {
            std::make_unique<perception::YoloConeDetector>(sys_cfg.yolo_detector),
            std::make_unique<perception::ClassicConeDetector>(roi_config, sys_cfg.classic_detector)
        };
    } catch (const std::exception& ex) {
        std::println(stderr, "Startup initialization failed ({}): {}", config_path, ex.what());
        return 1;
    }

    const perception::RoiMask roi_mask(roi_config);
    const camera::GroundProjector local_mapper(camera_cal, sys_cfg.local_mapper);
    tracking::ConeTracker cone_tracker(camera_cal, sys_cfg.cone_tracker);
    odometry::MonocularOdometry monocular_odometry(camera_cal, sys_cfg.odometry);
    mapping::GlobalConeMap global_cone_map(camera_cal, sys_cfg.global_map, roi_mask);
    loop_closure::LoopCloser loop_closer(sys_cfg.loop_closure);
    estimator::SlamBackend slam_backend(sys_cfg.slam_backend);
    planning::TrackReconstructor track_reconstructor(sys_cfg.track_reconstructor);

    std::vector<std::string> detector_names;
    detector_names.reserve(detectors.size());
    for (const auto& det : detectors) {
        detector_names.emplace_back(det->name());
    }

    // Open input video stream.
    cv::VideoCapture cap(video_path);
    if (!cap.isOpened()) {
        std::println(stderr, "Failed to open video: {}", video_path);
        return 1;
    }

    // Compute target frame period $T_{\text{frame}} = 1 / f_{\text{fps}}$ for real-time playback pacing.
    double fps = cap.get(cv::CAP_PROP_FPS);
    if (fps <= 0.0) {
        fps = sys_cfg.runtime.fallback_fps_hz;
    }
    const auto frame_period = std::chrono::duration<double>(1.0 / fps);
    const utils::Duration frame_dt = utils::duration(1.0 / fps);

    std::println(
        "Opened {} ({:.0f}x{:.0f} @ {:.3f} FPS) | config: {}",
        video_path,
        cap.get(cv::CAP_PROP_FRAME_WIDTH),
        cap.get(cv::CAP_PROP_FRAME_HEIGHT),
        fps,
        system_config_path
    );

    // Start the dedicated UI viewer thread.
    ui::Viewer viewer(std::move(detector_names), camera_cal, sys_cfg.ui);

    uint64_t frame_counter = 0;
    auto reset_pipeline = [&]() {
        frame_counter = 0;
        cone_tracker.reset();
        monocular_odometry.reset();
        global_cone_map.reset();
        loop_closer.reset();
        slam_backend.reset();
        track_reconstructor.reset();
    };

    cv::Mat frame;
    size_t last_det_idx = detectors.size();
    bool video_eof = false;
    auto next_frame_time = std::chrono::steady_clock::now();

    // Process video frames in real time and keep the UI open at EOF until the user closes the window.
    while (viewer.is_running()) {
        const bool paused = viewer.is_paused();
        const size_t det_idx = std::min(
            viewer.active_detector_index(),
            detectors.size() - 1
        );

        const auto frame_start = std::chrono::steady_clock::now();
        bool should_process = false;
        if (!video_eof && (!paused || frame.empty())) {
            cv::Mat next_frame;
            if (cap.read(next_frame)) {
                frame = std::move(next_frame);
                if (det_idx != last_det_idx && last_det_idx < detectors.size()) {
                    reset_pipeline();
                }
                should_process = true;
            } else {
                video_eof = true;
                if (frame.empty()) {
                    break;
                }
            }
        } else if (!frame.empty() && det_idx != last_det_idx) {
            // Reset temporal tracker, odometry, global map, and SLAM backend when switching detectors while paused or at EOF.
            reset_pipeline();
            should_process = true;
        }

        if (should_process) {
            // Measure perception + local mapping + temporal tracking compute latency.
            const auto vision_start = std::chrono::steady_clock::now();

            // Mask out skybox above horizon_y and the ego-vehicle polygon.
            cv::Mat masked_frame = roi_mask.apply(frame);

            // Run the currently selected cone detector on the ROI-masked frame.
            const std::vector<perception::ConeDetection> cones =
                detectors[det_idx]->detect(masked_frame);

            // Project detected 2D cones into the local vehicle ground frame with 2x2 covariance.
            const std::vector<camera::LocalConeObservation> local_cones =
                perception::project_detections_to_ground(local_mapper, cones);

            // Update temporal cone tracks and covariance-aware data association.
            const utils::FrameIndex current_frame_index{++frame_counter};
            tracking::TrackingResult tracking_res =
                cone_tracker.update(local_cones, current_frame_index, frame_dt);

            const auto vision_end = std::chrono::steady_clock::now();
            const double vision_ms =
                std::chrono::duration<double, std::milli>(vision_end - vision_start).count();

            // Estimate monocular relative SE(2) motion, associate/update persistent global cone landmarks,
            // and jointly optimize vehicle poses + cone landmarks in the factor-graph SLAM backend.
            const auto slam_start = std::chrono::steady_clock::now();
            const odometry::OdometryResult raw_odom_res =
                monocular_odometry.update(tracking_res.tracks, current_frame_index, frame_dt);
            const odometry::OdometryResult predicted_odom_res =
                slam_backend.predict_odometry(raw_odom_res);
            const loop_closure::MapLoopClosureStepResult map_lc_res =
                loop_closure::step_map_with_loop_closure(
                    global_cone_map,
                    loop_closer,
                    tracking_res.tracks,
                    predicted_odom_res
                );
            estimator::SlamBackendResult slam_res = slam_backend.update(
                monocular_odometry.trajectory(),
                global_cone_map.landmarks(),
                map_lc_res.loop_closure
            );
            if (slam_res.diagnostics.optimized_this_frame) {
                global_cone_map.sync_optimized_landmarks(
                    slam_res.optimized_landmarks,
                    slam_res.optimized_trajectory
                );
            }
            // Clear cached optimized_landmarks after sync (and on non-optimized frames) so build_slam_snapshot
            // always displays GlobalConeMap's latest synced/fused positions rather than stale cached estimates.
            slam_res.optimized_landmarks.clear();
            const auto& active_trajectory = !slam_res.optimized_trajectory.empty()
                ? slam_res.optimized_trajectory
                : monocular_odometry.trajectory();
            const geometry::Pose2d current_track_pose = !active_trajectory.empty()
                ? active_trajectory.back().world_from_vehicle
                : predicted_odom_res.current_pose;
            const bool open_track_with_local_tracks =
                !map_lc_res.loop_closure.diagnostics.lap_completed &&
                !tracking_res.tracks.empty();
            const bool should_reconstruct_track =
                slam_res.diagnostics.optimized_this_frame ||
                map_lc_res.map.diagnostics.newly_confirmed_count > 0 ||
                map_lc_res.map.diagnostics.new_landmarks_count > 0 ||
                map_lc_res.map.diagnostics.matched_count > 0 ||
                open_track_with_local_tracks ||
                track_reconstructor.latest_result().boundary_cones.empty();
            planning::TrackReconstructionResult track_recon_res = should_reconstruct_track
                ? track_reconstructor.reconstruct(
                      global_cone_map.landmarks(),
                      active_trajectory,
                      map_lc_res.loop_closure,
                      tracking_res.tracks,
                      current_track_pose
                  )
                : track_reconstructor.latest_result();
            const auto slam_end = std::chrono::steady_clock::now();
            const double slam_ms =
                std::chrono::duration<double, std::milli>(slam_end - slam_start).count();

            // Use MonocularOdometry's authoritative frame index so mid-run detector switches stay synchronized
            // with GlobalConeMap::last_observed_frame and SlamBackend::closure_frame_index.
            const uint64_t pipeline_frame_index = predicted_odom_res.frame_index.value;
            ui::SlamSnapshot slam_snapshot = ui::build_slam_snapshot(
                pipeline_frame_index,
                slam_ms,
                predicted_odom_res,
                tracking_res.tracks,
                global_cone_map.landmarks(),
                map_lc_res.map,
                map_lc_res.loop_closure,
                slam_res,
                monocular_odometry.trajectory(),
                std::move(track_recon_res),
                sys_cfg.ui.max_coasting_frames
            );

            // Draw detected cones, TrackIds, innovation vectors, and ambiguity flags.
            cv::Mat detections_frame = ui::draw_tracking_overlay(
                masked_frame,
                cones,
                tracking_res,
                local_mapper,
                sys_cfg.ui.max_coasting_frames
            );
            cv::Mat original_bgr = frame.clone();
            const auto frame_end = std::chrono::steady_clock::now();
            const double total_ms =
                std::chrono::duration<double, std::milli>(frame_end - frame_start).count();

            // Atomically publish paired immutable VisionSnapshot and SlamSnapshot to the UI thread.
            viewer.publish_frame_snapshots(
                ui::VisionSnapshot{
                    .frame_index = pipeline_frame_index,
                    .compute_ms = vision_ms,
                    .total_ms = total_ms,
                    .original_bgr = std::move(original_bgr),
                    .detections_bgr = std::move(detections_frame),
                    .tracks = std::move(tracking_res.tracks),
                    .associations = std::move(tracking_res.observation_associations),
                    .diagnostics = tracking_res.diagnostics
                },
                std::move(slam_snapshot)
            );
            last_det_idx = det_idx;
        }

        // Advance scheduled frame timestamp without accumulating lag if inference exceeded frame_period.
        const auto frame_duration =
            std::chrono::duration_cast<std::chrono::steady_clock::duration>(frame_period);
        const auto now = std::chrono::steady_clock::now();
        if (paused || video_eof) {
            next_frame_time = now + frame_duration;
        } else {
            next_frame_time = std::max(next_frame_time + frame_duration, now);
        }
        std::this_thread::sleep_until(next_frame_time);
    }

    viewer.stop();
    return 0;
}

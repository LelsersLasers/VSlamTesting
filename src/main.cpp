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
#include "config/camera_config_io.hpp"
#include "config/system_config.hpp"
#include "perception/classic_cone_detector.hpp"
#include "perception/cone_detector.hpp"
#include "perception/yolo_cone_detector.hpp"
#include "pipeline/vslam_pipeline.hpp"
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

    const pipeline::VslamPipelineConfig pipeline_cfg{
        .local_mapper = sys_cfg.local_mapper,
        .cone_tracker = sys_cfg.cone_tracker,
        .odometry = sys_cfg.odometry,
        .global_map = sys_cfg.global_map,
        .loop_closure = sys_cfg.loop_closure,
        .slam_backend = sys_cfg.slam_backend,
        .track_reconstructor = sys_cfg.track_reconstructor
    };
    pipeline::VslamPipeline vslam_pipeline(camera_cal, roi_config, pipeline_cfg);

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
        vslam_pipeline.reset();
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
            const utils::FrameIndex current_frame_index{++frame_counter};
            pipeline::PipelineStepResult step_res = vslam_pipeline.step(
                frame,
                current_frame_index,
                frame_dt,
                *detectors[det_idx]
            );

            // Use MonocularOdometry's authoritative frame index so mid-run detector switches stay synchronized
            // with GlobalConeMap::last_observed_frame and SlamBackend::closure_frame_index.
            const uint64_t pipeline_frame_index = step_res.frame_index.value;
            ui::SlamSnapshot slam_snapshot = ui::build_slam_snapshot(
                pipeline_frame_index,
                step_res.slam_ms,
                step_res.predicted_odometry,
                step_res.tracking.tracks,
                vslam_pipeline.landmarks(),
                step_res.map,
                step_res.loop_closure,
                step_res.slam,
                vslam_pipeline.raw_trajectory(),
                std::move(step_res.track_reconstruction),
                sys_cfg.ui.max_coasting_frames
            );

            // Draw detected cones, TrackIds, innovation vectors, and ambiguity flags.
            cv::Mat detections_frame = ui::draw_tracking_overlay(
                step_res.masked_frame,
                step_res.detections,
                step_res.tracking,
                vslam_pipeline.ground_projector(),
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
                    .compute_ms = step_res.vision_ms,
                    .total_ms = total_ms,
                    .original_bgr = std::move(original_bgr),
                    .detections_bgr = std::move(detections_frame),
                    .tracks = std::move(step_res.tracking.tracks),
                    .associations = std::move(step_res.tracking.observation_associations),
                    .diagnostics = step_res.tracking.diagnostics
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

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <memory>
#include <optional>
#include <print>
#include <stop_token>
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
#include "pipeline/snapshot_builder.hpp"
#include "pipeline/tracking_overlay.hpp"
#include "pipeline/vslam_pipeline.hpp"
#include "ui/viewer.hpp"
#include "utils/quantities.hpp"

namespace {

struct CliOptions {
    std::string system_config_path{"vslam_config.yaml"};
    std::vector<std::string> positional_args{};
    bool headless{false};
    std::optional<uint64_t> max_frames{};
    bool show_help{false};
};

[[nodiscard]] std::optional<CliOptions> parse_cli(int argc, char** argv) {
    CliOptions opts{};
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--help" || arg == "-h") {
            opts.show_help = true;
            return opts;
        }
        if (arg == "--config") {
            if (i + 1 >= argc) {
                std::println(stderr, "Missing path argument after --config");
                return std::nullopt;
            }
            opts.system_config_path = argv[++i];
        } else if (arg == "--headless") {
            opts.headless = true;
        } else if (arg == "--max-frames") {
            if (i + 1 >= argc) {
                std::println(stderr, "Missing integer argument after --max-frames");
                return std::nullopt;
            }
            try {
                opts.max_frames = std::stoull(argv[++i]);
            } catch (const std::exception&) {
                std::println(stderr, "Invalid integer for --max-frames");
                return std::nullopt;
            }
        } else if (arg.starts_with("--")) {
            std::println(stderr, "Unknown CLI option: {}", arg);
            return std::nullopt;
        } else {
            opts.positional_args.push_back(arg);
        }
    }
    if (opts.positional_args.size() > 2) {
        opts.system_config_path = opts.positional_args[2];
    }
    return opts;
}

int run_headless(
    cv::VideoCapture& cap,
    utils::Duration frame_dt,
    pipeline::VslamPipeline& vslam_pipeline,
    perception::IConeDetector& detector,
    std::optional<uint64_t> max_frames
) {
    cv::Mat frame;
    uint64_t frames_processed = 0;
    double sum_vision_ms = 0.0;
    double sum_slam_ms = 0.0;
    double max_slam_ms = 0.0;
    pipeline::PipelineStepResult last_step{};

    while ((!max_frames.has_value() || frames_processed < *max_frames) && cap.read(frame)) {
        const utils::FrameIndex frame_idx{++frames_processed};
        last_step = vslam_pipeline.step(frame, frame_idx, frame_dt, detector);
        sum_vision_ms += last_step.vision_ms;
        sum_slam_ms += last_step.slam_ms;
        max_slam_ms = std::max(max_slam_ms, last_step.slam_ms);
    }

    const double denom = std::max(1.0, static_cast<double>(frames_processed));
    const geometry::Pose2d& end_pose = last_step.slam.current_pose;
    std::println(
        "Headless summary | frames: {} | confirmed_landmarks: {} | verified_closures: {} | lap_completed: {} | end_pose: ({:.2f}m, {:.2f}m, {:+.1f} deg) | avg vision: {:.2f} ms | avg/max Odo+Map+SLAM: {:.2f}/{:.2f} ms",
        frames_processed,
        last_step.map.diagnostics.confirmed_landmarks,
        last_step.loop_closure.diagnostics.total_closures_verified,
        last_step.loop_closure.diagnostics.lap_completed ? "true" : "false",
        utils::siValue(end_pose.x()),
        utils::siValue(end_pose.y()),
        utils::degValue(end_pose.yaw),
        sum_vision_ms / denom,
        sum_slam_ms / denom,
        max_slam_ms
    );
    return 0;
}

} // namespace

// Entrypoint running perception, local mapping, temporal tracking, monocular odometry, and factor-graph SLAM.
// In GUI mode, GLFW/OpenGL/ImGui owns the main thread while VslamPipeline runs on a background worker thread.
int main(int argc, char** argv) {
    const auto opts_opt = parse_cli(argc, argv);
    if (!opts_opt.has_value()) {
        return 1;
    }
    const CliOptions& opts = *opts_opt;
    if (opts.show_help) {
        std::println(
            "Usage: vslam [video_path] [camera_config_path] [system_config_path] "
            "[--config <path>] [--headless] [--max-frames <N>]"
        );
        return 0;
    }

    // Load top-level system configuration YAML (strictly validated).
    config::SystemConfig sys_cfg;
    try {
        sys_cfg = config::load_system_config(opts.system_config_path, config::ConfigLoadMode::Strict);
    } catch (const std::exception& ex) {
        std::println(
            stderr,
            "Failed to load system configuration ({}): {}",
            opts.system_config_path,
            ex.what()
        );
        return 1;
    }

    const std::string video_path = !opts.positional_args.empty()
        ? opts.positional_args[0]
        : sys_cfg.runtime.default_video_path;
    const std::string config_path = (opts.positional_args.size() > 1)
        ? opts.positional_args[1]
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
        "Opened {} ({:.0f}x{:.0f} @ {:.3f} FPS) | config: {}{}",
        video_path,
        cap.get(cv::CAP_PROP_FRAME_WIDTH),
        cap.get(cv::CAP_PROP_FRAME_HEIGHT),
        fps,
        opts.system_config_path,
        opts.headless ? " [headless]" : ""
    );

    if (opts.headless) {
        return run_headless(cap, frame_dt, vslam_pipeline, *detectors[0], opts.max_frames);
    }

    std::vector<std::string> detector_names;
    detector_names.reserve(detectors.size());
    for (const auto& det : detectors) {
        detector_names.emplace_back(det->name());
    }

    ui::Viewer viewer(
        std::move(detector_names),
        camera_cal,
        sys_cfg.ui,
        vslam_pipeline.roi_mask().mask()
    );

    // Run VslamPipeline on a dedicated background worker thread while GLFW/OpenGL/ImGui owns the main thread.
    std::jthread pipeline_thread([&](std::stop_token stop_token) {
        uint64_t frame_counter = 0;
        pipeline::UiSnapshotBuilder snapshot_builder;
        auto reset_pipeline = [&]() {
            frame_counter = 0;
            vslam_pipeline.reset();
            snapshot_builder.reset();
        };

        cv::Mat frame;
        size_t last_det_idx = detectors.size();
        bool video_eof = false;
        auto next_frame_time = std::chrono::steady_clock::now();

        while (!stop_token.stop_requested() && viewer.is_running()) {
            const bool paused = viewer.is_paused();
            const size_t det_idx = std::min(
                viewer.active_detector_index(),
                detectors.size() - 1
            );

            const auto frame_start = std::chrono::steady_clock::now();
            bool should_process = false;
            const bool reached_limit =
                opts.max_frames.has_value() && frame_counter >= *opts.max_frames;
            if (!video_eof && !reached_limit && (!paused || frame.empty())) {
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
                        viewer.request_stop();
                        break;
                    }
                }
            } else if (!frame.empty() && det_idx != last_det_idx) {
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

                cv::Mat detections_frame = pipeline::draw_tracking_overlay(
                    step_res.masked_frame,
                    step_res.detections,
                    step_res.tracking,
                    vslam_pipeline.ground_projector(),
                    sys_cfg.ui.max_coasting_frames
                );
                const auto frame_end = std::chrono::steady_clock::now();
                const double total_ms =
                    std::chrono::duration<double, std::milli>(frame_end - frame_start).count();

                auto [vision_snapshot, slam_snapshot] = snapshot_builder.build(
                    frame,
                    std::move(detections_frame),
                    total_ms,
                    step_res,
                    vslam_pipeline,
                    sys_cfg.ui.max_coasting_frames
                );
                viewer.publish_frame_snapshots(std::move(vision_snapshot), std::move(slam_snapshot));
                last_det_idx = det_idx;
            }

            const auto frame_duration =
                std::chrono::duration_cast<std::chrono::steady_clock::duration>(frame_period);
            const auto now = std::chrono::steady_clock::now();
            if (paused || video_eof || reached_limit) {
                next_frame_time = now + frame_duration;
            } else {
                next_frame_time = std::max(next_frame_time + frame_duration, now);
            }
            std::this_thread::sleep_until(next_frame_time);
        }
    });

    const bool ui_ok = viewer.run();
    pipeline_thread.request_stop();
    if (pipeline_thread.joinable()) {
        pipeline_thread.join();
    }
    return ui_ok ? 0 : 1;
}

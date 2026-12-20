#include <algorithm>
#include <chrono>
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
#include "pipeline/snapshot_builder.hpp"
#include "pipeline/tracking_overlay.hpp"
#include "pipeline/vslam_pipeline.hpp"
#include "ui/viewer.hpp"
#include "utils/latency_stats.hpp"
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

void print_headless_latency_report(const pipeline::PipelineLatencySummary& lat) {
    const double budget_ms = lat.latest_frame_budget_ms;
    const double overrun_pct = 100.0 * lat.total_overrun_ratio();
    const double eff_fps = lat.effective_fps();

    std::println(
        "Latency (ms, win={}, budget={:.2f} ms):",
        lat.window_frames,
        budget_ms
    );
    std::println(
        "  Detection    | avg: {:6.2f} | p50: {:6.2f} | p95: {:6.2f} | max: {:6.2f}",
        lat.detection.run_mean_ms,
        lat.detection.p50_ms,
        lat.detection.p95_ms,
        lat.detection.run_max_ms
    );
    std::println(
        "  Association  | avg: {:6.2f} | p50: {:6.2f} | p95: {:6.2f} | max: {:6.2f} (track: {:.2f}, map/lc: {:.2f})",
        lat.association.run_mean_ms,
        lat.association.p50_ms,
        lat.association.p95_ms,
        lat.association.run_max_ms,
        lat.tracking_association.run_mean_ms,
        lat.map_association.run_mean_ms
    );
    std::println(
        "  Odometry     | avg: {:6.2f} | p50: {:6.2f} | p95: {:6.2f} | max: {:6.2f}",
        lat.odometry.run_mean_ms,
        lat.odometry.p50_ms,
        lat.odometry.p95_ms,
        lat.odometry.run_max_ms
    );
    std::println(
        "  Optimization | avg: {:6.2f} | p50: {:6.2f} | p95: {:6.2f} | max: {:6.2f} ({} solves; amortized: {:.2f} ms/frame)",
        lat.optimization_solve.run_mean_ms,
        lat.optimization_solve.p50_ms,
        lat.optimization_solve.p95_ms,
        lat.optimization_solve.run_max_ms,
        lat.optimization_solve.total_samples,
        lat.optimization_all.run_mean_ms
    );
    std::println(
        "  Planning     | avg: {:6.2f} | p50: {:6.2f} | p95: {:6.2f} | max: {:6.2f}",
        lat.planning.run_mean_ms,
        lat.planning.p50_ms,
        lat.planning.p95_ms,
        lat.planning.run_max_ms
    );
    std::println(
        "  End-to-End   | avg: {:6.2f} | p50: {:6.2f} | p95: {:6.2f} | max: {:6.2f} | overruns: {}/{} ({:.1f}%) | rate: {:.1f} Hz",
        lat.end_to_end.run_mean_ms,
        lat.end_to_end.p50_ms,
        lat.end_to_end.p95_ms,
        lat.end_to_end.run_max_ms,
        lat.total_overrun_count,
        lat.total_frames,
        overrun_pct,
        eff_fps
    );
}

int run_headless(
    cv::VideoCapture& cap,
    utils::Duration frame_dt,
    pipeline::VslamPipeline& vslam_pipeline,
    std::optional<uint64_t> max_frames
) {
    cv::Mat frame;
    uint64_t frames_processed = 0;
    pipeline::PipelineStepResult last_step{};

    while ((!max_frames.has_value() || frames_processed < *max_frames) && cap.read(frame)) {
        const utils::FrameIndex frame_idx{++frames_processed};
        last_step = vslam_pipeline.step(frame, frame_idx, frame_dt);
    }

    const geometry::Pose2d& end_pose = last_step.slam.current_pose;
    std::println(
        "Headless summary | frames: {} | confirmed_landmarks: {} | verified_closures: {} | lap_completed: {} | end_pose: ({:.2f}m, {:.2f}m, {:+.1f} deg)",
        frames_processed,
        last_step.map.diagnostics.confirmed_landmarks,
        last_step.loop_closure.diagnostics.total_closures_verified,
        last_step.loop_closure.diagnostics.lap_completed ? "true" : "false",
        utils::siValue(end_pose.x()),
        utils::siValue(end_pose.y()),
        utils::degValue(end_pose.yaw)
    );
    print_headless_latency_report(vslam_pipeline.latency_summary());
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

    // Parse per-dataset camera configuration YAML and initialize the VSLAM pipeline (including YOLO ONNX model).
    camera::CameraCalibration camera_cal;
    std::optional<pipeline::VslamPipeline> vslam_pipeline;
    try {
        const YAML::Node config_root = YAML::LoadFile(config_path);
        const perception::RoiConfig roi_config = config::load_roi_config(config_root);
        camera_cal = config::load_camera_calibration(config_root);
        const pipeline::VslamPipelineConfig pipeline_cfg{
            .yolo_detector = sys_cfg.yolo_detector,
            .local_mapper = sys_cfg.local_mapper,
            .cone_tracker = sys_cfg.cone_tracker,
            .odometry = sys_cfg.odometry,
            .global_map = sys_cfg.global_map,
            .loop_closure = sys_cfg.loop_closure,
            .slam_backend = sys_cfg.slam_backend,
            .track_reconstructor = sys_cfg.track_reconstructor,
            .latency_window_frames = sys_cfg.runtime.latency_window_frames
        };
        vslam_pipeline.emplace(camera_cal, roi_config, pipeline_cfg);
    } catch (const std::exception& ex) {
        std::println(stderr, "Startup initialization failed ({}): {}", config_path, ex.what());
        return 1;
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
        "Opened {} ({:.0f}x{:.0f} @ {:.3f} FPS) | config: {}{}",
        video_path,
        cap.get(cv::CAP_PROP_FRAME_WIDTH),
        cap.get(cv::CAP_PROP_FRAME_HEIGHT),
        fps,
        opts.system_config_path,
        opts.headless ? " [headless]" : ""
    );

    if (opts.headless) {
        return run_headless(cap, frame_dt, *vslam_pipeline, opts.max_frames);
    }

    ui::Viewer viewer(
        camera_cal,
        sys_cfg.ui,
        vslam_pipeline->roi_mask().mask()
    );

    // Run VslamPipeline on a dedicated background worker thread while GLFW/OpenGL/ImGui owns the main thread.
    std::jthread pipeline_thread([&](std::stop_token stop_token) {
        uint64_t frame_counter = 0;
        pipeline::UiSnapshotBuilder snapshot_builder;
        bool video_eof = false;
        auto next_frame_time = std::chrono::steady_clock::now();

        while (!stop_token.stop_requested() && viewer.is_running()) {
            const bool paused = viewer.is_paused();
            const bool reached_limit =
                opts.max_frames.has_value() && frame_counter >= *opts.max_frames;

            if (!video_eof && !reached_limit && (!paused || frame_counter == 0)) {
                cv::Mat frame;
                if (cap.read(frame)) {
                    const utils::SteadyTimePoint frame_captured_at =
                        std::chrono::steady_clock::now();
                    const utils::FrameIndex current_frame_index{++frame_counter};
                    pipeline::PipelineStepResult step_res =
                        vslam_pipeline->step(frame, current_frame_index, frame_dt);

                    const utils::SteadyTimePoint overlay_start =
                        std::chrono::steady_clock::now();
                    cv::Mat detections_frame = pipeline::draw_tracking_overlay(
                        step_res.masked_frame,
                        step_res.detections,
                        step_res.tracking,
                        vslam_pipeline->ground_projector(),
                        sys_cfg.ui.max_coasting_frames
                    );
                    const double overlay_ms =
                        utils::elapsed_ms(overlay_start, std::chrono::steady_clock::now());

                    auto [vision_snapshot, slam_snapshot] = snapshot_builder.build(
                        frame,
                        std::move(detections_frame),
                        frame_captured_at,
                        overlay_ms,
                        step_res,
                        *vslam_pipeline,
                        sys_cfg.ui.max_coasting_frames
                    );
                    viewer.publish_frame_snapshots(std::move(vision_snapshot), std::move(slam_snapshot));
                } else {
                    video_eof = true;
                    if (frame_counter == 0) {
                        viewer.request_stop();
                        break;
                    }
                }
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

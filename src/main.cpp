#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <print>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <opencv2/videoio.hpp>
#include <yaml-cpp/yaml.h>

#include "mapping/local_cone_mapper.hpp"
#include "perception/classic_cone_detector.hpp"
#include "perception/cone_detector.hpp"
#include "perception/roi_mask.hpp"
#include "perception/yolo_cone_detector.hpp"
#include "tracking/cone_tracker.hpp"
#include "ui/tracking_overlay.hpp"
#include "ui/viewer.hpp"
#include "ui/vision_snapshot.hpp"
#include "utils/quantities.hpp"

// Entrypoint running the video perception, local mapping, and temporal tracking pipeline.
int main(int argc, char** argv) {
    // Parse optional CLI overrides for video and camera YAML paths.
    const std::string video_path =
        (argc > 1) ? argv[1] : "input/bcn_trackdrive/video.mp4";
    const std::string config_path =
        (argc > 2) ? argv[2] : "input/bcn_trackdrive/camera_config.yaml";

    // Parse camera configuration YAML once for ROI masking, camera projection, and temporal tracking.
    const YAML::Node config_root = YAML::LoadFile(config_path);
    const perception::RoiConfig roi_config = perception::load_roi_config(config_root);
    const perception::RoiMask roi_mask(roi_config);
    const mapping::CameraCalibration camera_cal =
        mapping::load_camera_calibration(config_root);
    const mapping::LocalConeMapper local_mapper(camera_cal);
    tracking::ConeTracker cone_tracker(camera_cal);

    // Instantiate both YOLO (ONNX Runtime) and Classic CV detectors behind IConeDetector.
    std::array<std::unique_ptr<perception::IConeDetector>, 2> detectors = {
        std::make_unique<perception::YoloConeDetector>(),
        std::make_unique<perception::ClassicConeDetector>(
            perception::ClassicConeDetectorConfig{
                .horizon_y = roi_config.horizon_y
            }
        )
    };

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
        fps = 24.0;
    }
    const auto frame_period = std::chrono::duration<double>(1.0 / fps);
    const utils::Duration frame_dt = utils::duration(1.0 / fps);

    std::println(
        "Opened {} ({:.0f}x{:.0f} @ {:.3f} FPS)",
        video_path,
        cap.get(cv::CAP_PROP_FRAME_WIDTH),
        cap.get(cv::CAP_PROP_FRAME_HEIGHT),
        fps
    );

    // Start the dedicated UI viewer thread.
    ui::Viewer viewer(std::move(detector_names), camera_cal);

    cv::Mat frame;
    uint64_t frame_index = 0;
    size_t last_det_idx = detectors.size();
    auto next_frame_time = std::chrono::steady_clock::now();

    // Process video frames in real time until EOF or the user closes the UI window.
    while (viewer.is_running()) {
        const bool paused = viewer.is_paused();
        const size_t det_idx = std::min(
            viewer.active_detector_index(),
            detectors.size() - 1
        );

        bool should_process = false;
        if (!paused || frame.empty()) {
            if (!cap.read(frame)) {
                break;
            }
            ++frame_index;
            if (det_idx != last_det_idx && last_det_idx < detectors.size()) {
                cone_tracker.reset();
            }
            should_process = true;
        } else if (det_idx != last_det_idx) {
            // Reset temporal tracker and re-evaluate the current paused frame when switching detectors.
            cone_tracker.reset();
            should_process = true;
        }

        if (should_process) {
            // Measure perception + local mapping + temporal tracking compute latency.
            const auto compute_start = std::chrono::steady_clock::now();

            // Mask out skybox above horizon_y and the ego-vehicle polygon.
            const cv::Mat masked_frame = roi_mask.apply(frame);

            // Run the currently selected cone detector on the ROI-masked frame.
            const std::vector<perception::ConeDetection> cones =
                detectors[det_idx]->detect(masked_frame);

            // Project detected 2D cones into the local vehicle ground frame with 2x2 covariance.
            std::vector<mapping::LocalConeObservation> local_cones =
                local_mapper.project(cones);

            // Update temporal cone tracks and covariance-aware data association.
            tracking::TrackingResult tracking_res =
                cone_tracker.update(local_cones, frame_dt);

            const auto compute_end = std::chrono::steady_clock::now();
            const double compute_ms =
                std::chrono::duration<double, std::milli>(compute_end - compute_start).count();

            // Draw detected cones, TrackIds, innovation vectors, and ambiguity flags.
            cv::Mat detections_frame = ui::draw_tracking_overlay(
                masked_frame,
                cones,
                tracking_res,
                local_mapper
            );

            // Publish immutable VisionSnapshot to the UI thread.
            viewer.publish_vision_snapshot(ui::VisionSnapshot{
                .frame_index = frame_index,
                .compute_ms = compute_ms,
                .original_bgr = frame,
                .masked_bgr = masked_frame,
                .detections_bgr = std::move(detections_frame),
                .local_cones = std::move(local_cones),
                .tracks = std::move(tracking_res.tracks),
                .associations = std::move(tracking_res.observation_associations),
                .diagnostics = tracking_res.diagnostics
            });
            last_det_idx = det_idx;
        }

        // Advance scheduled frame timestamp without accumulating lag if inference exceeded frame_period.
        const auto frame_duration =
            std::chrono::duration_cast<std::chrono::steady_clock::duration>(frame_period);
        const auto now = std::chrono::steady_clock::now();
        if (paused) {
            next_frame_time = now + frame_duration;
        } else {
            next_frame_time = std::max(next_frame_time + frame_duration, now);
        }
        std::this_thread::sleep_until(next_frame_time);
    }

    viewer.stop();
    return 0;
}

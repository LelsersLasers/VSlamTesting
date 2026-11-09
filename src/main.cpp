#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <memory>
#include <print>
#include <string>
#include <thread>
#include <vector>

#include <opencv2/videoio.hpp>

#include "mapping/local_cone_mapper.hpp"
#include "perception/classic_cone_detector.hpp"
#include "perception/cone_detector.hpp"
#include "perception/roi_mask.hpp"
#include "perception/yolo_cone_detector.hpp"
#include "ui/viewer.hpp"

// Entrypoint running the video perception & local mapping pipeline and feeding the UI thread.
int main(int argc, char** argv) {
    // Parse optional CLI overrides for video and camera YAML paths.
    const std::string video_path =
        (argc > 1) ? argv[1] : "input/bcn_trackdrive/video.mp4";
    const std::string config_path =
        (argc > 2) ? argv[2] : "input/bcn_trackdrive/camera_config.yaml";

    // Load ROI mask and camera calibration parameters from the camera YAML configuration.
    const perception::RoiConfig roi_config = perception::load_roi_config(config_path);
    const perception::RoiMask roi_mask(roi_config);
    const mapping::CameraCalibration camera_cal =
        mapping::load_camera_calibration(config_path);
    const mapping::LocalConeMapper local_mapper(camera_cal);

    // Instantiate both YOLO (ONNX Runtime) and Classic CV detectors behind IConeDetector.
    std::array<std::unique_ptr<perception::IConeDetector>, 2> detectors = {
        std::make_unique<perception::YoloConeDetector>(),
        std::make_unique<perception::ClassicConeDetector>(
            perception::ClassicConeDetectorConfig{
                .horizon_y = roi_config.horizon_y
            }
        )
    };

    // Open input video stream.
    cv::VideoCapture cap(video_path);
    if (!cap.isOpened()) {
        std::println(stderr, "Failed to open video: {}", video_path);
        return 1;
    }

    // Compute target frame period from video FPS for real-time playback pacing.
    double fps = cap.get(cv::CAP_PROP_FPS);
    if (fps <= 0.0) {
        fps = 24.0;
    }
    const auto frame_period = std::chrono::duration<double>(1.0 / fps);

    std::println(
        "Opened {} ({:.0f}x{:.0f} @ {:.3f} FPS)",
        video_path,
        cap.get(cv::CAP_PROP_FRAME_WIDTH),
        cap.get(cv::CAP_PROP_FRAME_HEIGHT),
        fps
    );

    // Start the dedicated UI viewer thread.
    ui::Viewer viewer;

    cv::Mat frame;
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
            should_process = true;
        } else if (det_idx != last_det_idx) {
            // Re-evaluate the current paused frame when the user switches cone detectors.
            should_process = true;
        }

        if (should_process) {
            // Measure perception + local mapping compute time.
            const auto compute_start = std::chrono::steady_clock::now();

            // Mask out skybox above horizon_y and the ego-vehicle polygon.
            const cv::Mat masked_frame = roi_mask.apply(frame);

            // Run the currently selected cone detector on the ROI-masked frame.
            const std::vector<perception::ConeDetection> cones =
                detectors[det_idx]->detect(masked_frame);

            // Project detected 2D cones into the local vehicle ground frame with 2x2 covariance.
            const std::vector<mapping::LocalConeObservation> local_cones =
                local_mapper.project(cones);

            const auto compute_end = std::chrono::steady_clock::now();
            const double compute_ms =
                std::chrono::duration<double, std::milli>(compute_end - compute_start).count();

            // Draw detected cone bounding boxes, ground contact keypoints, and labels.
            const cv::Mat detections_frame = perception::draw_cone_detections(
                masked_frame,
                cones
            );

            // Publish raw, masked, annotated frames, local cone map, and compute time to the UI.
            viewer.update_frames(
                frame,
                masked_frame,
                detections_frame,
                local_cones,
                compute_ms
            );
            last_det_idx = det_idx;
        }

        // Sleep until the next scheduled frame timestamp to maintain real-time cadence.
        const auto frame_duration =
            std::chrono::duration_cast<std::chrono::steady_clock::duration>(frame_period);
        if (paused) {
            next_frame_time = std::chrono::steady_clock::now() + frame_duration;
        } else {
            next_frame_time += frame_duration;
        }
        std::this_thread::sleep_until(next_frame_time);
    }

    viewer.stop();
    return 0;
}

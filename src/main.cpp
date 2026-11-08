#include <chrono>
#include <print>
#include <string>
#include <thread>

#include <opencv2/videoio.hpp>

#include "perception/roi_mask.hpp"
#include "ui/viewer.hpp"

int main(int argc, char** argv) {
    const std::string video_path =
        (argc > 1) ? argv[1] : "input/bcn_trackdrive/video.mp4";
    const std::string config_path =
        (argc > 2) ? argv[2] : "input/bcn_trackdrive/camera_config.yaml";

    const perception::RoiConfig roi_config = perception::load_roi_config(config_path);
    const perception::RoiMask roi_mask(roi_config);

    cv::VideoCapture cap(video_path);
    if (!cap.isOpened()) {
        std::println(stderr, "Failed to open video: {}", video_path);
        return 1;
    }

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

    ui::Viewer viewer;

    cv::Mat frame;
    auto next_frame_time = std::chrono::steady_clock::now();

    while (viewer.is_running() && cap.read(frame)) {
        const cv::Mat masked_frame = roi_mask.apply(frame);
        viewer.update_frames(frame, masked_frame);

        next_frame_time += std::chrono::duration_cast<std::chrono::steady_clock::duration>(
            frame_period
        );
        std::this_thread::sleep_until(next_frame_time);
    }

    viewer.stop();
    return 0;
}

#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "camera/camera_calibration.hpp"
#include "ui/frame_snapshot.hpp"
#include "ui/gl_helpers.hpp"
#include "ui/ui_config.hpp"

namespace ui {

// Main-thread GLFW/OpenGL3/ImGui dashboard viewer displaying video frames, temporal tracks,
// local cone map, global factor-graph SLAM map, and 3D follow-camera track view.
//
// Threading model:
//   - Call `run()` on the process main thread (GLFW requires window/event ownership on the main thread).
//   - Background pipeline worker thread publishes immutable snapshots via `publish_frame_snapshots(...)`
//     and polls `is_running()`, `is_paused()`, and `active_detector_index()`.
class Viewer {
public:
    explicit Viewer(
        std::vector<std::string> detector_names,
        const camera::CameraCalibration& calibration,
        const UiConfig& ui_config = {},
        const cv::Mat& roi_binary_mask = {}
    );

    ~Viewer() = default;

    Viewer(const Viewer&) = delete;
    Viewer& operator=(const Viewer&) = delete;
    Viewer(Viewer&&) = delete;
    Viewer& operator=(Viewer&&) = delete;

    // Initializes GLFW/OpenGL/ImGui, runs the UI render/event loop on the calling (main) thread until
    // the window is closed or `request_stop()` is called, then shuts down cleanly.
    // Returns false if GLFW/OpenGL window initialization fails.
    [[nodiscard]] bool run();

    // Atomically publishes pre-allocated immutable VisionFrameData and SlamFrameData snapshots
    // (mutex is held only for sequence increment and pointer swap — zero heap allocation under lock).
    void publish_frame_snapshots(
        std::shared_ptr<const VisionFrameData> vision_snapshot,
        std::shared_ptr<const SlamFrameData> slam_snapshot
    );

    // Signals the main-thread UI loop to exit cleanly.
    void request_stop() noexcept;

    [[nodiscard]] size_t active_detector_index() const noexcept;
    [[nodiscard]] bool is_paused() const noexcept;
    [[nodiscard]] bool is_running() const noexcept;

private:
    void sync_snapshots(
        FrameTexture& original_tex,
        FrameTexture& detections_tex,
        std::shared_ptr<const VisionFrameData>& active_vision_snapshot,
        std::shared_ptr<const SlamFrameData>& active_slam_snapshot,
        uint64_t& active_vision_seq,
        uint64_t& active_slam_seq
    );

    std::vector<std::string> detector_names;
    camera::CameraCalibration calibration;
    UiConfig ui_config{};
    cv::Mat roi_binary_mask_{};
    std::atomic<bool> running{true};
    std::atomic<bool> stop_requested{false};
    std::atomic<bool> paused{false};
    std::atomic<size_t> detector_index{0};

    std::mutex snapshot_mutex;
    uint64_t latest_vision_sequence{0};
    uint64_t latest_slam_sequence{0};
    std::shared_ptr<const VisionFrameData> latest_vision_snapshot{
        std::make_shared<const VisionFrameData>()
    };
    std::shared_ptr<const SlamFrameData> latest_slam_snapshot{
        std::make_shared<const SlamFrameData>()
    };
};

} // namespace ui

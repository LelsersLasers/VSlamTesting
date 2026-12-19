#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <stop_token>
#include <string>
#include <thread>
#include <vector>

#include "camera/camera_calibration.hpp"
#include "ui/frame_snapshot.hpp"
#include "ui/gl_helpers.hpp"
#include "ui/ui_config.hpp"

namespace ui {

// Dashboard UI displaying video frames, temporal tracks, local cone map,
// global factor-graph SLAM map, and 3D follow-camera track view.
class Viewer {
public:
    explicit Viewer(
        std::vector<std::string> detector_names,
        const camera::CameraCalibration& calibration,
        const UiConfig& ui_config = {}
    );

    ~Viewer();

    Viewer(const Viewer&) = delete;
    Viewer& operator=(const Viewer&) = delete;
    Viewer(Viewer&&) = delete;
    Viewer& operator=(Viewer&&) = delete;

    // Atomically publishes pre-allocated immutable VisionFrameData and SlamFrameData snapshots
    // (mutex is held only for sequence assignment and pointer swap — zero heap allocation under lock).
    void publish_frame_snapshots(
        std::shared_ptr<const VisionFrameData> vision_snapshot,
        std::shared_ptr<const SlamFrameData> slam_snapshot
    );

    [[nodiscard]] size_t active_detector_index() const noexcept;
    [[nodiscard]] bool is_paused() const noexcept;
    [[nodiscard]] bool is_running() const noexcept;

    void stop();

private:
    void render_loop(std::stop_token stop_token);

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
    std::atomic<bool> running{true};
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

    std::jthread render_thread;
};

} // namespace ui

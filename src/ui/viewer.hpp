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

#include "mapping/local_cone_mapper.hpp"
#include "ui/gl_helpers.hpp"
#include "ui/slam_snapshot.hpp"
#include "ui/vision_snapshot.hpp"

namespace ui {

// Dedicated background render-thread UI displaying video frames, temporal tracks, local cone map,
// and the global monocular trajectory + pose telemetry panel.
class Viewer {
public:
    // Launches the background GLFW/OpenGL3/ImGui render thread with detector names and camera calibration.
    explicit Viewer(
        std::vector<std::string> detector_names,
        const mapping::CameraCalibration& calibration
    );

    // Stops and joins the background render thread on destruction.
    ~Viewer();

    Viewer(const Viewer&) = delete;
    Viewer& operator=(const Viewer&) = delete;
    Viewer(Viewer&&) = delete;
    Viewer& operator=(Viewer&&) = delete;

    // Publishes an immutable per-frame VisionSnapshot to the render thread.
    void publish_vision_snapshot(VisionSnapshot snapshot);

    // Publishes an immutable SlamSnapshot to the render thread.
    void publish_slam_snapshot(SlamSnapshot snapshot);

    // Returns the index of the currently selected cone detector from the UI radio buttons.
    [[nodiscard]] size_t active_detector_index() const noexcept;

    // Returns true when video playback is paused from the UI.
    [[nodiscard]] bool is_paused() const noexcept;

    // Returns true while the UI window remains open and active.
    [[nodiscard]] bool is_running() const noexcept;

    // Requests render-thread termination and waits for it to join.
    void stop();

private:
    // Main loop executed on the dedicated UI render thread.
    void render_loop(std::stop_token stop_token);

    // Uploads newly published BGR frames and updates the render-thread VisionSnapshot, SlamSnapshot, and trajectory.
    void sync_snapshots(
        FrameTexture& original_tex,
        FrameTexture& masked_tex,
        FrameTexture& detections_tex,
        std::shared_ptr<const VisionSnapshot>& active_vision_snapshot,
        std::shared_ptr<const SlamSnapshot>& active_slam_snapshot,
        std::vector<odometry::TrajectoryNode>& active_trajectory
    );

    std::vector<std::string> detector_names;
    mapping::CameraCalibration calibration;
    std::atomic<bool> running{true};
    std::atomic<bool> paused{false};
    std::atomic<size_t> detector_index{0};

    std::mutex snapshot_mutex;
    uint64_t next_vision_sequence{1};
    uint64_t next_slam_sequence{1};
    bool pending_trajectory_reset{false};
    std::vector<odometry::TrajectoryNode> pending_trajectory_nodes{};
    std::shared_ptr<const VisionSnapshot> latest_vision_snapshot{
        std::make_shared<const VisionSnapshot>()
    };
    std::shared_ptr<const SlamSnapshot> latest_slam_snapshot{
        std::make_shared<const SlamSnapshot>()
    };

    std::jthread render_thread;
};

} // namespace ui

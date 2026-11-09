#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <stop_token>
#include <thread>
#include <vector>

#include <opencv2/core.hpp>

#include "mapping/local_cone_mapper.hpp"

namespace ui {

// OpenGL 2D texture handle and metadata for rendering a video frame in ImGui.
struct FrameTexture {
    uint32_t id{0};
    int32_t width{0};
    int32_t height{0};
    uint64_t sequence{0};
};

// Dedicated background render-thread UI displaying video frames and the local 2D cone map.
class Viewer {
public:
    // Launches the background GLFW/OpenGL3/ImGui render thread.
    Viewer();

    // Stops and joins the background render thread on destruction.
    ~Viewer();

    Viewer(const Viewer&) = delete;
    Viewer& operator=(const Viewer&) = delete;
    Viewer(Viewer&&) = delete;
    Viewer& operator=(Viewer&&) = delete;

    // Converts BGR frames to RGBA and publishes frames + local cones to the render thread.
    void update_frames(
        const cv::Mat& original_bgr,
        const cv::Mat& masked_bgr,
        const cv::Mat& detections_bgr,
        const std::vector<mapping::LocalConeObservation>& local_cones,
        double compute_ms
    );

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

    // Uploads newly published RGBA frames and copies local cones when sequence advances.
    void sync_frame_textures(
        FrameTexture& original_tex,
        FrameTexture& masked_tex,
        FrameTexture& detections_tex,
        std::vector<mapping::LocalConeObservation>& local_cones
    );

    std::atomic<bool> running{true};
    std::atomic<bool> paused{false};
    std::atomic<size_t> detector_index{0};
    std::atomic<double> latest_compute_ms{0.0};
    std::mutex frame_mutex;
    cv::Mat latest_original_rgba;
    cv::Mat latest_masked_rgba;
    cv::Mat latest_detections_rgba;
    std::vector<mapping::LocalConeObservation> latest_local_cones;
    uint64_t frame_sequence{0};

    std::jthread render_thread;
};

} // namespace ui

#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <stop_token>
#include <string>
#include <thread>
#include <vector>

#include <opencv2/core.hpp>

#include "mapping/local_cone_mapper.hpp"
#include "ui/gl_helpers.hpp"

namespace ui {

// Dedicated background render-thread UI displaying video frames and the local 2D cone map.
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

    // Publishes BGR frames and local cones to the render thread.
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

    // Uploads newly published BGR frames and copies local cones when sequence advances.
    void sync_frame_textures(
        FrameTexture& original_tex,
        FrameTexture& masked_tex,
        FrameTexture& detections_tex,
        std::vector<mapping::LocalConeObservation>& local_cones
    );

    std::vector<std::string> detector_names;
    mapping::CameraCalibration calibration;
    std::atomic<bool> running{true};
    std::atomic<bool> paused{false};
    std::atomic<size_t> detector_index{0};
    std::atomic<double> latest_compute_ms{0.0};
    std::mutex frame_mutex;
    cv::Mat latest_original_bgr;
    cv::Mat latest_masked_bgr;
    cv::Mat latest_detections_bgr;
    std::vector<mapping::LocalConeObservation> latest_local_cones;
    uint64_t frame_sequence{0};

    std::jthread render_thread;
};

} // namespace ui

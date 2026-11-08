#pragma once

#include <atomic>
#include <cstdint>
#include <mutex>
#include <stop_token>
#include <thread>

#include <opencv2/core.hpp>

namespace ui {

class Viewer {
public:
    Viewer();
    ~Viewer();

    Viewer(const Viewer&) = delete;
    Viewer& operator=(const Viewer&) = delete;
    Viewer(Viewer&&) = delete;
    Viewer& operator=(Viewer&&) = delete;

    void update_frame(const cv::Mat& bgr_frame);
    [[nodiscard]] bool is_running() const noexcept;
    void stop();

private:
    void render_loop(std::stop_token stop_token);

    std::atomic<bool> running_{true};
    mutable std::mutex frame_mutex_;
    cv::Mat latest_rgba_frame_;
    std::uint64_t frame_sequence_{0};

    std::jthread render_thread_;
};

} // namespace ui

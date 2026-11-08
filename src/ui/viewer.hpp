#pragma once

#include <atomic>
#include <cstdint>
#include <mutex>
#include <stop_token>
#include <thread>

#include <opencv2/core.hpp>

namespace ui {

struct FrameTexture {
    unsigned int id{0};
    int width{0};
    int height{0};
    std::uint64_t sequence{0};
};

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
    void sync_frame_texture(FrameTexture& tex);

    std::atomic<bool> running{true};
    std::mutex frame_mutex;
    cv::Mat latest_rgba_frame;
    std::uint64_t frame_sequence{0};

    std::jthread render_thread;
};

} // namespace ui

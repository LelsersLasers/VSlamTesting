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

    void update_frames(const cv::Mat& original_bgr, const cv::Mat& masked_bgr);
    [[nodiscard]] bool is_running() const noexcept;
    void stop();

private:
    void render_loop(std::stop_token stop_token);
    void sync_frame_textures(FrameTexture& original_tex, FrameTexture& masked_tex);

    std::atomic<bool> running{true};
    std::mutex frame_mutex;
    cv::Mat latest_original_rgba;
    cv::Mat latest_masked_rgba;
    std::uint64_t frame_sequence{0};

    std::jthread render_thread;
};

} // namespace ui

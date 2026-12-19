#pragma once

#include <cstdint>

#include <GLFW/glfw3.h>
#include <imgui.h>
#include <opencv2/core.hpp>

namespace ui {

// OpenGL 2D texture handle and metadata for rendering a video frame in ImGui.
struct FrameTexture {
    uint32_t id{0};
    int32_t width{0};
    int32_t height{0};
    uint64_t sequence{0};
};

// Initializes GLFW and creates an OpenGL 3.3 Core Profile window context.
[[nodiscard]] GLFWwindow* init_window(
    int32_t width,
    int32_t height,
    const char* title
);

// Initializes Dear ImGui context and binds GLFW + OpenGL3 backends.
void init_imgui(GLFWwindow* window);

// Allocates and configures a 2D OpenGL texture for video frame display.
[[nodiscard]] FrameTexture create_frame_texture();

// Releases an OpenGL texture handle if allocated.
void destroy_frame_texture(FrameTexture& tex);

// Uploads a 3-channel BGR cv::Mat buffer directly into an OpenGL texture using GL_BGR.
void upload_bgr_to_texture(FrameTexture& tex, const cv::Mat& bgr);

// Uploads a 4-channel BGRA cv::Mat buffer directly into an OpenGL RGBA8 texture using GL_BGRA.
void upload_bgra_to_texture(FrameTexture& tex, const cv::Mat& bgra);

// Computes the largest 2D size that fits inside avail while preserving aspect ratio:
// $$ s = \min\left(\frac{W_{\text{avail}}}{W_{\text{tex}}},\; \frac{H_{\text{avail}}}{H_{\text{tex}}}\right), \quad (W', H') = (s\, W_{\text{tex}},\; s\, H_{\text{tex}}) $$
[[nodiscard]] ImVec2 compute_aspect_fit_size(
    float tex_w,
    float tex_h,
    ImVec2 avail
) noexcept;

// Clears the OpenGL framebuffer, renders ImGui draw data, and swaps window buffers.
void present_frame(GLFWwindow* window);

// Shuts down ImGui backends, destroys the GLFW window, and terminates GLFW.
void shutdown_imgui_and_window(GLFWwindow* window);

} // namespace ui

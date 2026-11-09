#include "ui/viewer.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include <GLFW/glfw3.h>
#include <imgui.h>
#include <imgui_impl_glfw.h>
#include <imgui_impl_opengl3.h>

#include "ui/local_map_panel.hpp"

namespace ui {

// Draws a bordered ImGui child panel containing a titled, aspect-fitted video texture.
static void draw_frame_panel(
    const char* panel_id,
    const char* title,
    const FrameTexture& tex,
    ImVec2 panel_size
) {
    if (ImGui::BeginChild(panel_id, panel_size, ImGuiChildFlags_Borders)) {
        ImGui::TextUnformatted(title);
        ImGui::Separator();

        // Render aspect-fitted image when valid texture data is present.
        if (tex.width > 0 && tex.height > 0) {
            const ImVec2 avail = ImGui::GetContentRegionAvail();
            const ImVec2 img_size = compute_aspect_fit_size(
                static_cast<float>(tex.width),
                static_cast<float>(tex.height),
                avail
            );
            ImGui::Image(static_cast<ImTextureID>(tex.id), img_size);
        } else {
            ImGui::TextDisabled("Waiting for video frame...");
        }
    }
    ImGui::EndChild();
}

// Builds the full-window 2x2 ImGui workspace with playback controls, detector selector, and four panels.
static void draw_workspace(
    const FrameTexture& original_tex,
    const FrameTexture& masked_tex,
    const FrameTexture& detections_tex,
    const std::vector<mapping::LocalConeObservation>& local_cones,
    const std::vector<std::string>& detector_names,
    const mapping::CameraCalibration& calibration,
    std::atomic<bool>& paused,
    std::atomic<size_t>& detector_index,
    double compute_ms
) {
    ImGui_ImplOpenGL3_NewFrame();
    ImGui_ImplGlfw_NewFrame();
    ImGui::NewFrame();

    // Pin the host ImGui window to cover the entire GLFW viewport.
    const ImGuiViewport* viewport = ImGui::GetMainViewport();
    ImGui::SetNextWindowPos(viewport->WorkPos);
    ImGui::SetNextWindowSize(viewport->WorkSize);
    constexpr ImGuiWindowFlags host_flags =
        ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove |
        ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoBringToFrontOnFocus;

    if (ImGui::Begin("VSLAM Workspace", nullptr, host_flags)) {
        // Render pause/resume button and handle Spacebar shortcut.
        bool is_paused = paused.load(std::memory_order_relaxed);
        const char* pause_label = is_paused ? "Resume (Space)" : "Pause (Space)";
        if (ImGui::Button(pause_label, ImVec2(130.0f, 0.0f)) ||
            ImGui::IsKeyPressed(ImGuiKey_Space, false)) {
            is_paused = !is_paused;
            paused.store(is_paused, std::memory_order_relaxed);
        }
        ImGui::SameLine(0.0f, 16.0f);

        // Render radio buttons dynamically from registered IConeDetector names.
        ImGui::TextUnformatted("Cone Detector:");
        const size_t active_idx = detector_index.load(std::memory_order_relaxed);
        for (size_t i = 0; i < detector_names.size(); ++i) {
            ImGui::SameLine();
            if (ImGui::RadioButton(detector_names[i].c_str(), active_idx == i)) {
                detector_index.store(i, std::memory_order_relaxed);
            }
        }
        ImGui::SameLine(0.0f, 24.0f);
        ImGui::Text("Compute Time: %.3f ms", compute_ms);
        ImGui::Separator();

        // Split workspace into a symmetric 2x2 grid.
        const ImVec2 avail = ImGui::GetContentRegionAvail();
        const float spacing_x = ImGui::GetStyle().ItemSpacing.x;
        const float spacing_y = ImGui::GetStyle().ItemSpacing.y;
        const float row_height = std::max(0.0f, (avail.y - spacing_y) * 0.5f);
        const float col_width = std::max(0.0f, (avail.x - spacing_x) * 0.5f);

        // Top row: 1. Original Frame (left) and 2. ROI Masked Frame (right).
        draw_frame_panel(
            "OriginalFramePanel",
            "1. Original Frame (Raw Video)",
            original_tex,
            ImVec2(col_width, row_height)
        );
        ImGui::SameLine();
        draw_frame_panel(
            "MaskedFramePanel",
            "2. ROI Masked Frame",
            masked_tex,
            ImVec2(0.0f, row_height)
        );

        // Bottom row: 3. Cone Detections (left) and 4. Local Cone Map (right).
        draw_frame_panel(
            "DetectionsFramePanel",
            "3. Cone Detections (Bounding Boxes + Ground Base Keypoints)",
            detections_tex,
            ImVec2(col_width, 0.0f)
        );
        ImGui::SameLine();
        draw_local_map_panel(
            "LocalMapPanel",
            "4. Local Cone Map (Top-Down 2D + Uncertainty)",
            local_cones,
            calibration,
            ImVec2(0.0f, 0.0f)
        );
    }
    ImGui::End();
}

// Destroys OpenGL textures, shuts down ImGui backends, and terminates GLFW.
static void shutdown_ui(
    GLFWwindow* window,
    FrameTexture& original_tex,
    FrameTexture& masked_tex,
    FrameTexture& detections_tex
) {
    destroy_frame_texture(original_tex);
    destroy_frame_texture(masked_tex);
    destroy_frame_texture(detections_tex);
    shutdown_imgui_and_window(window);
}

Viewer::Viewer(
    std::vector<std::string> detector_names,
    const mapping::CameraCalibration& calibration
)
    : detector_names(std::move(detector_names)),
      calibration(calibration),
      render_thread([this](std::stop_token stop_token) { this->render_loop(stop_token); }) {}

Viewer::~Viewer() {
    this->stop();
}

void Viewer::update_frames(
    const cv::Mat& original_bgr,
    const cv::Mat& masked_bgr,
    const cv::Mat& detections_bgr,
    const std::vector<mapping::LocalConeObservation>& local_cones,
    double compute_ms
) {
    if (original_bgr.empty() || masked_bgr.empty() || detections_bgr.empty()) {
        return;
    }

    // Store latest per-frame perception compute latency in milliseconds.
    this->latest_compute_ms.store(compute_ms, std::memory_order_relaxed);

    // Clone BGR frames outside the lock so the pipeline thread can mutate its working Mats.
    cv::Mat original_copy = original_bgr.clone();
    cv::Mat masked_copy = masked_bgr.clone();
    cv::Mat detections_copy = detections_bgr.clone();

    // Swap latest BGR frame buffers and local cone observations under lock.
    std::scoped_lock lock(this->frame_mutex);
    this->latest_original_bgr = std::move(original_copy);
    this->latest_masked_bgr = std::move(masked_copy);
    this->latest_detections_bgr = std::move(detections_copy);
    this->latest_local_cones = local_cones;
    ++this->frame_sequence;
}

size_t Viewer::active_detector_index() const noexcept {
    return this->detector_index.load(std::memory_order_relaxed);
}

bool Viewer::is_paused() const noexcept {
    return this->paused.load(std::memory_order_relaxed);
}

bool Viewer::is_running() const noexcept {
    return this->running.load(std::memory_order_relaxed);
}

void Viewer::stop() {
    this->running.store(false, std::memory_order_relaxed);
    if (this->render_thread.joinable()) {
        this->render_thread.request_stop();
        this->render_thread.join();
    }
}

void Viewer::sync_frame_textures(
    FrameTexture& original_tex,
    FrameTexture& masked_tex,
    FrameTexture& detections_tex,
    std::vector<mapping::LocalConeObservation>& local_cones
) {
    cv::Mat local_original_bgr;
    cv::Mat local_masked_bgr;
    cv::Mat local_detections_bgr;
    {
        // Copy shallow cv::Mat headers and local cones under lock when sequence advances.
        std::scoped_lock lock(this->frame_mutex);
        if (this->frame_sequence == original_tex.sequence || this->latest_original_bgr.empty()) {
            return;
        }
        local_original_bgr = this->latest_original_bgr;
        local_masked_bgr = this->latest_masked_bgr;
        local_detections_bgr = this->latest_detections_bgr;
        local_cones = this->latest_local_cones;
        original_tex.sequence = this->frame_sequence;
        masked_tex.sequence = this->frame_sequence;
        detections_tex.sequence = this->frame_sequence;
    }
    // Upload BGR pixel data directly to GPU textures after releasing the mutex.
    upload_bgr_to_texture(original_tex, local_original_bgr);
    upload_bgr_to_texture(masked_tex, local_masked_bgr);
    upload_bgr_to_texture(detections_tex, local_detections_bgr);
}

void Viewer::render_loop(std::stop_token stop_token) {
    // Initialize window, OpenGL context, and ImGui on the render thread.
    GLFWwindow* window = init_window(1440, 960, "VSLAM Testing");
    if (window == nullptr) {
        this->running.store(false, std::memory_order_relaxed);
        return;
    }

    init_imgui(window);
    FrameTexture original_tex = create_frame_texture();
    FrameTexture masked_tex = create_frame_texture();
    FrameTexture detections_tex = create_frame_texture();
    std::vector<mapping::LocalConeObservation> local_cones;

    // Poll events, upload new video frames, and render UI until stopped or closed.
    while (!stop_token.stop_requested() && !glfwWindowShouldClose(window)) {
        glfwPollEvents();
        this->sync_frame_textures(
            original_tex,
            masked_tex,
            detections_tex,
            local_cones
        );
        draw_workspace(
            original_tex,
            masked_tex,
            detections_tex,
            local_cones,
            this->detector_names,
            this->calibration,
            this->paused,
            this->detector_index,
            this->latest_compute_ms.load(std::memory_order_relaxed)
        );
        present_frame(window);
    }

    this->running.store(false, std::memory_order_relaxed);
    shutdown_ui(
        window,
        original_tex,
        masked_tex,
        detections_tex
    );
}

} // namespace ui

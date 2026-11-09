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

// Builds the full-window 2x2 ImGui workspace with playback controls, detector selector,
// tracking diagnostics, and four visualization panels.
static void draw_workspace(
    const FrameTexture& original_tex,
    const FrameTexture& masked_tex,
    const FrameTexture& detections_tex,
    const VisionSnapshot& snapshot,
    const std::vector<std::string>& detector_names,
    const mapping::CameraCalibration& calibration,
    std::atomic<bool>& paused,
    std::atomic<size_t>& detector_index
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
        ImGui::SameLine(0.0f, 20.0f);
        const tracking::TrackingDiagnostics& diag = snapshot.diagnostics;
        ImGui::Text(
            "Frame #%llu | Tracks: %zu conf, %zu tent, %zu coast | Match: %zu | Amb: %zu | Compute: %.2f ms",
            static_cast<unsigned long long>(snapshot.frame_index),
            diag.confirmed_tracks,
            diag.tentative_tracks,
            diag.coasting_count,
            diag.matched_count,
            diag.ambiguous_count,
            snapshot.compute_ms
        );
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

        // Bottom row: 3. Cone Detections & Tracking (left) and 4. Local Tracked Cone Map (right).
        draw_frame_panel(
            "DetectionsFramePanel",
            "3. Cone Detections & Temporal Tracking (Track IDs + Innovation + Ambiguity)",
            detections_tex,
            ImVec2(col_width, 0.0f)
        );
        ImGui::SameLine();
        draw_local_map_panel(
            "LocalMapPanel",
            "4. Local Cone Map (Top-Down 2D Tracks + Uncertainty)",
            snapshot.tracks,
            snapshot.associations,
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

void Viewer::publish_vision_snapshot(VisionSnapshot snapshot) {
    if (snapshot.original_bgr.empty() ||
        snapshot.masked_bgr.empty() ||
        snapshot.detections_bgr.empty()) {
        return;
    }

    // Clone BGR Mats outside the lock so the pipeline thread can reuse its working buffers.
    snapshot.original_bgr = snapshot.original_bgr.clone();
    snapshot.masked_bgr = snapshot.masked_bgr.clone();
    snapshot.detections_bgr = snapshot.detections_bgr.clone();

    std::scoped_lock lock(this->snapshot_mutex);
    snapshot.sequence = this->latest_snapshot.sequence + 1;
    this->latest_snapshot = std::move(snapshot);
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

void Viewer::sync_snapshot(
    FrameTexture& original_tex,
    FrameTexture& masked_tex,
    FrameTexture& detections_tex,
    VisionSnapshot& active_snapshot
) {
    {
        // Copy snapshot metadata, tracks, and shallow cv::Mat headers under lock when sequence advances.
        std::scoped_lock lock(this->snapshot_mutex);
        if (this->latest_snapshot.sequence == active_snapshot.sequence ||
            this->latest_snapshot.original_bgr.empty()) {
            return;
        }
        active_snapshot = this->latest_snapshot;
        original_tex.sequence = active_snapshot.sequence;
        masked_tex.sequence = active_snapshot.sequence;
        detections_tex.sequence = active_snapshot.sequence;
    }

    // Upload BGR pixel data directly to GPU textures after releasing the mutex.
    upload_bgr_to_texture(original_tex, active_snapshot.original_bgr);
    upload_bgr_to_texture(masked_tex, active_snapshot.masked_bgr);
    upload_bgr_to_texture(detections_tex, active_snapshot.detections_bgr);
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
    VisionSnapshot active_snapshot{};

    // Poll events, upload new video frames, and render UI until stopped or closed.
    while (!stop_token.stop_requested() && !glfwWindowShouldClose(window)) {
        glfwPollEvents();
        this->sync_snapshot(
            original_tex,
            masked_tex,
            detections_tex,
            active_snapshot
        );
        draw_workspace(
            original_tex,
            masked_tex,
            detections_tex,
            active_snapshot,
            this->detector_names,
            this->calibration,
            this->paused,
            this->detector_index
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

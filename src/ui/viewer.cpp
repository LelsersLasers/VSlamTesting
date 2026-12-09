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

#include "ui/camera_overlay_panel.hpp"
#include "ui/global_map_panel.hpp"
#include "ui/local_map_panel.hpp"
#include "ui/track_3d_panel.hpp"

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

// Builds the full-window ImGui workspace with playback controls, detector selector,
// and a 2x2 grid of perception, local-map, and factor-graph SLAM map + trajectory panels.
static void draw_workspace(
    const FrameTexture& original_tex,
    const FrameTexture& detections_tex,
    const VisionSnapshot& vision_snapshot,
    const SlamSnapshot& slam_snapshot,
    const std::vector<std::string>& detector_names,
    const mapping::CameraCalibration& calibration,
    const UiConfig& ui_config,
    std::atomic<bool>& paused,
    std::atomic<size_t>& detector_index,
    CameraOverlayOptions& camera_overlay_options,
    GlobalMapDisplayOptions& global_map_options,
    Track3dDisplayOptions& track_3d_options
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

        const tracking::TrackingDiagnostics& diag = vision_snapshot.diagnostics;
        ImGui::Text(
            "Frame #%llu | Tracks: %zu conf, %zu tent, %zu coast | Match: %zu | Amb: %zu | Vision: %.2f ms | Odo/Map/SLAM: %.2f ms | Total: %.2f ms",
            static_cast<unsigned long long>(vision_snapshot.frame_index),
            diag.confirmed_tracks,
            diag.tentative_tracks,
            diag.coasting_count,
            diag.matched_count,
            diag.ambiguous_count,
            vision_snapshot.compute_ms,
            slam_snapshot.compute_ms,
            vision_snapshot.total_ms
        );
        ImGui::Separator();

        // Split workspace into a 2-row layout for the 5 views:
        // Row 1 (3 columns): 1. Original Frame, 2. Cone Detections & Tracking, 3. Local Cone Map.
        // Row 2 (2 columns): 4. Factor-Graph SLAM Global Map (2D), 5. 3D Track View (Rigid Follow Camera).
        const ImVec2 avail = ImGui::GetContentRegionAvail();
        const float spacing_x = ImGui::GetStyle().ItemSpacing.x;
        const float spacing_y = ImGui::GetStyle().ItemSpacing.y;
        const float row_height = std::max(0.0f, (avail.y - spacing_y) * 0.5f);
        const float top_col_width = std::max(0.0f, (avail.x - 2.0f * spacing_x) / 3.0f);
        const float bottom_col_width = std::max(0.0f, (avail.x - spacing_x) * 0.5f);

        // Row 1: 1. Calibrated 3D Camera Overlay (left), 2. Cone Detections & Temporal Tracking (middle), 3. Local Cone Map (right).
        draw_camera_overlay_panel(
            "OriginalFramePanel",
            "1. Camera 3D Overlay",
            original_tex,
            vision_snapshot.tracks,
            slam_snapshot,
            calibration,
            ImVec2(top_col_width, row_height),
            camera_overlay_options,
            ui_config
        );
        ImGui::SameLine();
        draw_frame_panel(
            "DetectionsFramePanel",
            "2. Cone Detections & Temporal Tracking (Track IDs + Innovation + Ambiguity)",
            detections_tex,
            ImVec2(top_col_width, row_height)
        );
        ImGui::SameLine();
        draw_local_map_panel(
            "LocalMapPanel",
            "3. Local Cone Map (Top-Down 2D Tracks + Uncertainty)",
            vision_snapshot.tracks,
            vision_snapshot.associations,
            vision_snapshot.diagnostics,
            calibration,
            ImVec2(0.0f, row_height),
            ui_config
        );

        // Row 2: 4. Factor-Graph SLAM Global Map (left) and 5. 3D Track View (right).
        draw_global_map_panel(
            "GlobalMapPanel",
            "4. Factor-Graph SLAM Global Map & Optimized Trajectory",
            slam_snapshot,
            ImVec2(bottom_col_width, 0.0f),
            global_map_options,
            ui_config
        );
        ImGui::SameLine();
        draw_track_3d_panel(
            "Track3dPanel",
            "5. 3D Track View (Rigid Follow Camera)",
            vision_snapshot.tracks,
            slam_snapshot,
            ImVec2(0.0f, 0.0f),
            track_3d_options,
            ui_config
        );
    }
    ImGui::End();
}

// Destroys OpenGL textures, shuts down ImGui backends, and terminates GLFW.
static void shutdown_ui(
    GLFWwindow* window,
    FrameTexture& original_tex,
    FrameTexture& detections_tex
) {
    destroy_frame_texture(original_tex);
    destroy_frame_texture(detections_tex);
    shutdown_imgui_and_window(window);
}

Viewer::Viewer(
    std::vector<std::string> detector_names,
    const mapping::CameraCalibration& calibration,
    const UiConfig& ui_config
)
    : detector_names(std::move(detector_names)),
      calibration(calibration),
      ui_config(ui_config),
      render_thread([this](std::stop_token stop_token) { this->render_loop(stop_token); }) {}

Viewer::~Viewer() {
    this->stop();
}

void Viewer::publish_frame_snapshots(VisionSnapshot vision_snapshot, SlamSnapshot slam_snapshot) {
    std::scoped_lock lock(this->snapshot_mutex);
    if (!vision_snapshot.original_bgr.empty() && !vision_snapshot.detections_bgr.empty()) {
        vision_snapshot.sequence = this->next_vision_sequence++;
        this->latest_vision_snapshot =
            std::make_shared<const VisionSnapshot>(std::move(vision_snapshot));
    }
    slam_snapshot.sequence = this->next_slam_sequence++;
    this->latest_slam_snapshot =
        std::make_shared<const SlamSnapshot>(std::move(slam_snapshot));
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

void Viewer::sync_snapshots(
    FrameTexture& original_tex,
    FrameTexture& detections_tex,
    std::shared_ptr<const VisionSnapshot>& active_vision_snapshot,
    std::shared_ptr<const SlamSnapshot>& active_slam_snapshot
) {
    bool upload_textures = false;
    {
        // Share immutable VisionSnapshot and SlamSnapshot pointers under lock without copying vectors or Mats.
        std::scoped_lock lock(this->snapshot_mutex);
        if (this->latest_vision_snapshot->sequence != active_vision_snapshot->sequence &&
            !this->latest_vision_snapshot->original_bgr.empty()) {
            active_vision_snapshot = this->latest_vision_snapshot;
            original_tex.sequence = active_vision_snapshot->sequence;
            detections_tex.sequence = active_vision_snapshot->sequence;
            upload_textures = true;
        }
        if (this->latest_slam_snapshot->sequence != active_slam_snapshot->sequence) {
            active_slam_snapshot = this->latest_slam_snapshot;
        }
    }

    if (upload_textures) {
        // Upload BGR pixel data directly to GPU textures after releasing the mutex.
        upload_bgr_to_texture(original_tex, active_vision_snapshot->original_bgr);
        upload_bgr_to_texture(detections_tex, active_vision_snapshot->detections_bgr);
    }
}

void Viewer::render_loop(std::stop_token stop_token) {
    // Initialize window, OpenGL context, and ImGui on the render thread.
    GLFWwindow* window = init_window(
        this->ui_config.window_width_px,
        this->ui_config.window_height_px,
        "VSLAM Testing"
    );
    if (window == nullptr) {
        this->running.store(false, std::memory_order_relaxed);
        return;
    }

    init_imgui(window);
    FrameTexture original_tex = create_frame_texture();
    FrameTexture detections_tex = create_frame_texture();
    std::shared_ptr<const VisionSnapshot> active_vision_snapshot =
        std::make_shared<const VisionSnapshot>();
    std::shared_ptr<const SlamSnapshot> active_slam_snapshot =
        std::make_shared<const SlamSnapshot>();
    CameraOverlayOptions camera_overlay_options{};
    GlobalMapDisplayOptions global_map_options{};
    Track3dDisplayOptions track_3d_options{};

    // Poll events, upload new video frames, and render UI until stopped or closed.
    while (!stop_token.stop_requested() && !glfwWindowShouldClose(window)) {
        glfwPollEvents();
        this->sync_snapshots(
            original_tex,
            detections_tex,
            active_vision_snapshot,
            active_slam_snapshot
        );
        draw_workspace(
            original_tex,
            detections_tex,
            *active_vision_snapshot,
            *active_slam_snapshot,
            this->detector_names,
            this->calibration,
            this->ui_config,
            this->paused,
            this->detector_index,
            camera_overlay_options,
            global_map_options,
            track_3d_options
        );
        present_frame(window);
    }

    this->running.store(false, std::memory_order_relaxed);
    shutdown_ui(
        window,
        original_tex,
        detections_tex
    );
}

} // namespace ui

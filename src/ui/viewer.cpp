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
#include "ui/global_map_overlays.hpp"
#include "ui/global_map_panel.hpp"
#include "ui/ground_bev_projector.hpp"
#include "ui/local_map_panel.hpp"
#include "ui/track_3d_panel.hpp"

namespace ui {

namespace {

void draw_frame_panel(
    const char* panel_id,
    const char* title,
    const FrameTexture& tex,
    ImVec2 panel_size
) {
    if (ImGui::BeginChild(panel_id, panel_size, ImGuiChildFlags_Borders)) {
        ImGui::TextUnformatted(title);
        ImGui::Separator();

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

void draw_workspace(
    const FrameTexture& original_tex,
    const FrameTexture& detections_tex,
    const FrameTexture& bev_tex,
    const VisionFrameData& vision_snapshot,
    const SlamFrameData& slam_snapshot,
    const std::vector<std::string>& detector_names,
    const camera::CameraCalibration& calibration,
    const UiConfig& ui_config,
    std::atomic<bool>& paused,
    std::atomic<size_t>& detector_index,
    CameraOverlayOptions& camera_overlay_options,
    LocalMapDisplayOptions& local_map_options,
    GlobalMapDisplayOptions& global_map_options,
    Track3dDisplayOptions& track_3d_options,
    bool& telemetry_expanded
) {
    ImGui_ImplOpenGL3_NewFrame();
    ImGui_ImplGlfw_NewFrame();
    ImGui::NewFrame();

    const ImGuiViewport* viewport = ImGui::GetMainViewport();
    ImGui::SetNextWindowPos(viewport->WorkPos);
    ImGui::SetNextWindowSize(viewport->WorkSize);
    constexpr ImGuiWindowFlags host_flags =
        ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove |
        ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoBringToFrontOnFocus;

    if (ImGui::Begin("VSLAM Workspace", nullptr, host_flags)) {
        bool is_paused = paused.load(std::memory_order_relaxed);
        const char* pause_label = is_paused ? "Resume (Space)" : "Pause (Space)";
        if (ImGui::Button(pause_label, ImVec2(130.0f, 0.0f)) ||
            ImGui::IsKeyPressed(ImGuiKey_Space, false)) {
            is_paused = !is_paused;
            paused.store(is_paused, std::memory_order_relaxed);
        }
        ImGui::SameLine(0.0f, 16.0f);

        ImGui::TextUnformatted("Cone Detector:");
        const size_t active_idx = detector_index.load(std::memory_order_relaxed);
        for (size_t i = 0; i < detector_names.size(); ++i) {
            ImGui::SameLine();
            if (ImGui::RadioButton(detector_names[i].c_str(), active_idx == i)) {
                detector_index.store(i, std::memory_order_relaxed);
            }
        }

        ImGui::Text(
            "Frame #%llu | Tracks: %zu conf, %zu tent, %zu coast | Match: %zu | Amb: %zu | Vision: %.2f ms | Odo/Map/SLAM: %.2f ms | Total: %.2f ms",
            static_cast<unsigned long long>(vision_snapshot.frame_index),
            vision_snapshot.confirmed_tracks,
            vision_snapshot.tentative_tracks,
            vision_snapshot.coasting_count,
            vision_snapshot.matched_count,
            vision_snapshot.ambiguous_count,
            vision_snapshot.compute_ms,
            slam_snapshot.compute_ms,
            vision_snapshot.total_ms
        );
        ImGui::Separator();

        const ImVec2 avail = ImGui::GetContentRegionAvail();
        const float spacing_x = ImGui::GetStyle().ItemSpacing.x;
        const float spacing_y = ImGui::GetStyle().ItemSpacing.y;
        const float bottom_bar_height = compute_workspace_telemetry_bar_height(
            slam_snapshot,
            telemetry_expanded,
            avail.x
        );
        const float panels_height = std::max(0.0f, avail.y - bottom_bar_height - spacing_y);
        const float row_height = std::max(0.0f, (panels_height - spacing_y) * 0.5f);
        const float top_col_width = std::max(0.0f, (avail.x - 2.0f * spacing_x) / 3.0f);
        const float bottom_col_width = std::max(0.0f, (avail.x - spacing_x) * 0.5f);

        draw_camera_overlay_panel(
            "OriginalFramePanel",
            "1. Camera 3D Overlay",
            original_tex,
            vision_snapshot,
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
            "3. Local BEV Map",
            bev_tex,
            vision_snapshot,
            slam_snapshot,
            calibration,
            ImVec2(0.0f, row_height),
            local_map_options,
            ui_config
        );

        draw_global_map_panel(
            "GlobalMapPanel",
            "4. Factor-Graph SLAM Global Map & Optimized Trajectory",
            slam_snapshot,
            ImVec2(bottom_col_width, row_height),
            global_map_options,
            ui_config
        );
        ImGui::SameLine();
        draw_track_3d_panel(
            "Track3dPanel",
            "5. 3D Track View (Rigid Follow Camera)",
            vision_snapshot,
            slam_snapshot,
            ImVec2(0.0f, row_height),
            track_3d_options,
            ui_config
        );

        ImGui::Separator();
        draw_workspace_telemetry_bar(slam_snapshot, telemetry_expanded);
    }
    ImGui::End();
}

void shutdown_ui(
    GLFWwindow* window,
    FrameTexture& original_tex,
    FrameTexture& detections_tex,
    FrameTexture& bev_tex
) {
    destroy_frame_texture(original_tex);
    destroy_frame_texture(detections_tex);
    destroy_frame_texture(bev_tex);
    shutdown_imgui_and_window(window);
}

} // namespace

Viewer::Viewer(
    std::vector<std::string> detector_names,
    const camera::CameraCalibration& calibration,
    const UiConfig& ui_config,
    const cv::Mat& roi_binary_mask
)
    : detector_names(std::move(detector_names)),
      calibration(calibration),
      ui_config(ui_config),
      roi_binary_mask_(roi_binary_mask.empty() ? cv::Mat{} : roi_binary_mask.clone()) {}

void Viewer::publish_frame_snapshots(
    std::shared_ptr<const VisionFrameData> vision_snapshot,
    std::shared_ptr<const SlamFrameData> slam_snapshot
) {
    std::scoped_lock lock(this->snapshot_mutex);
    if (vision_snapshot && !vision_snapshot->original_bgr.empty() &&
        !vision_snapshot->detections_bgr.empty()) {
        ++this->latest_vision_sequence;
        this->latest_vision_snapshot = std::move(vision_snapshot);
    }
    if (slam_snapshot) {
        ++this->latest_slam_sequence;
        this->latest_slam_snapshot = std::move(slam_snapshot);
    }
}

void Viewer::request_stop() noexcept {
    this->stop_requested.store(true, std::memory_order_relaxed);
    this->running.store(false, std::memory_order_relaxed);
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

void Viewer::sync_snapshots(
    FrameTexture& original_tex,
    FrameTexture& detections_tex,
    std::shared_ptr<const VisionFrameData>& active_vision_snapshot,
    std::shared_ptr<const SlamFrameData>& active_slam_snapshot,
    uint64_t& active_vision_seq,
    uint64_t& active_slam_seq
) {
    bool upload_textures = false;
    {
        std::scoped_lock lock(this->snapshot_mutex);
        if (this->latest_vision_sequence != active_vision_seq &&
            this->latest_vision_snapshot &&
            !this->latest_vision_snapshot->original_bgr.empty()) {
            active_vision_snapshot = this->latest_vision_snapshot;
            active_vision_seq = this->latest_vision_sequence;
            original_tex.sequence = active_vision_seq;
            detections_tex.sequence = active_vision_seq;
            upload_textures = true;
        }
        if (this->latest_slam_sequence != active_slam_seq && this->latest_slam_snapshot) {
            active_slam_snapshot = this->latest_slam_snapshot;
            active_slam_seq = this->latest_slam_sequence;
        }
    }

    if (upload_textures) {
        upload_bgr_to_texture(original_tex, active_vision_snapshot->original_bgr);
        upload_bgr_to_texture(detections_tex, active_vision_snapshot->detections_bgr);
    }
}

bool Viewer::run() {
    GLFWwindow* window = init_window(
        this->ui_config.window_width_px,
        this->ui_config.window_height_px,
        "VSLAM Testing"
    );
    if (window == nullptr) {
        this->running.store(false, std::memory_order_relaxed);
        return false;
    }

    init_imgui(window);
    FrameTexture original_tex = create_frame_texture();
    FrameTexture detections_tex = create_frame_texture();
    FrameTexture bev_tex = create_frame_texture();
    GroundBevProjector bev_projector(
        this->calibration,
        this->ui_config.local_map,
        this->roi_binary_mask_
    );
    std::shared_ptr<const VisionFrameData> active_vision_snapshot =
        std::make_shared<const VisionFrameData>();
    std::shared_ptr<const SlamFrameData> active_slam_snapshot =
        std::make_shared<const SlamFrameData>();
    uint64_t active_vision_seq = 0;
    uint64_t active_slam_seq = 0;
    CameraOverlayOptions camera_overlay_options{};
    LocalMapDisplayOptions local_map_options{};
    GlobalMapDisplayOptions global_map_options{};
    Track3dDisplayOptions track_3d_options{};
    bool telemetry_expanded = false;

    while (!this->stop_requested.load(std::memory_order_relaxed) &&
           !glfwWindowShouldClose(window)) {
        glfwPollEvents();
        this->sync_snapshots(
            original_tex,
            detections_tex,
            active_vision_snapshot,
            active_slam_snapshot,
            active_vision_seq,
            active_slam_seq
        );
        if (local_map_options.show_camera_projection &&
            bev_tex.sequence != active_vision_seq &&
            !active_vision_snapshot->original_bgr.empty()) {
            const cv::Mat& bev_bgra =
                bev_projector.project_to_bgra(active_vision_snapshot->original_bgr);
            if (!bev_bgra.empty()) {
                upload_bgra_to_texture(bev_tex, bev_bgra);
            }
            bev_tex.sequence = active_vision_seq;
        }
        draw_workspace(
            original_tex,
            detections_tex,
            bev_tex,
            *active_vision_snapshot,
            *active_slam_snapshot,
            this->detector_names,
            this->calibration,
            this->ui_config,
            this->paused,
            this->detector_index,
            camera_overlay_options,
            local_map_options,
            global_map_options,
            track_3d_options,
            telemetry_expanded
        );
        present_frame(window);
    }

    this->running.store(false, std::memory_order_relaxed);
    shutdown_ui(window, original_tex, detections_tex, bev_tex);
    return true;
}

} // namespace ui

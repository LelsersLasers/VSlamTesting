#pragma once

#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

#include <imgui.h>

#include "geometry/frames.hpp"
#include "tracking/cone_tracker.hpp"
#include "ui/slam_snapshot.hpp"
#include "utils/quantities.hpp"

namespace ui {

// Display and frustum constants for the 3D rigid follow-camera track panel.
inline constexpr utils::Length TRACK_3D_GRID_STEP = utils::length(2.0);
inline constexpr utils::Length TRACK_3D_GRID_HALF_SPAN = utils::length(36.0);
inline constexpr double TRACK_3D_ELLIPSE_SIGMA = 2.0;
inline constexpr uint32_t TRACK_3D_MAX_COASTING_FRAMES = 2;
inline constexpr double TRACK_3D_CONE_VISUAL_SCALE = 1.35;

// Extrinsic and intrinsic parameters for the rigid 3rd-person chase camera in the vehicle frame $\mathcal{F}_v$.
struct ChaseCameraConfig {
    utils::Position3d mount_position{utils::pos3d(-4.2, 0.0, 2.1)};
    utils::Angle roll{utils::angle(0.0)};
    utils::Angle pitch{utils::degAngle(18.0)};
    utils::Angle yaw{utils::angle(0.0)};
    utils::Angle hfov{utils::degAngle(70.0)};
    utils::Length near_clip_z{utils::length(0.25)};
    utils::Length far_clip_z{utils::length(72.0)};
};

// Perspective 3D viewport transforming world ($\mathcal{F}_w$) and vehicle ($\mathcal{F}_v$) points into
// chase-camera optical coordinates ($\mathcal{F}_c$) and projecting them onto ImGui screen pixels.
class ChaseViewport {
public:
    ChaseViewport(
        ImVec2 canvas_min,
        ImVec2 canvas_max,
        const geometry::Pose2d& world_from_vehicle,
        const ChaseCameraConfig& config = {}
    ) noexcept;

    // Transforms a 2D world position $(X_w, Y_w)$ at height $Z_w$ into the vehicle frame $\mathcal{F}_v$.
    [[nodiscard]] utils::Position3d world_to_vehicle(
        const utils::Position2d& world_xy,
        utils::Length z = utils::length(0.0)
    ) const noexcept;

    // Transforms a 3D point in the vehicle frame $\mathcal{F}_v$ into the chase camera optical frame $\mathcal{F}_c$.
    [[nodiscard]] utils::Position3d vehicle_to_camera(
        const utils::Position3d& point_veh
    ) const noexcept;

    // Transforms a 2D world position $(X_w, Y_w)$ at height $Z_w$ directly into the chase camera optical frame $\mathcal{F}_c$.
    [[nodiscard]] utils::Position3d world_to_camera(
        const utils::Position2d& world_xy,
        utils::Length z = utils::length(0.0)
    ) const noexcept;

    // Projects a 3D point in the chase camera optical frame $\mathcal{F}_c$ to screen coordinates $(u, v)$
    // when $Z_c \ge z_{\text{near}}$, or returns std::nullopt if behind the near clipping plane.
    [[nodiscard]] std::optional<ImVec2> project_camera_point(
        const utils::Position3d& point_cam
    ) const noexcept;

    // Projects a 3D vehicle-frame point $\mathbf{p}_v$ to screen coordinates $(u, v)$ if in front of the near plane.
    [[nodiscard]] std::optional<ImVec2> project_vehicle_point(
        const utils::Position3d& point_veh
    ) const noexcept;

    // Projects a world position $(X_w, Y_w, Z_w)$ to screen coordinates $(u, v)$ if in front of the near plane.
    [[nodiscard]] std::optional<ImVec2> project_world_point(
        const utils::Position2d& world_xy,
        utils::Length z = utils::length(0.0)
    ) const noexcept;

    // Clips a 3D line segment in camera coordinates against $[z_{\text{near}}, z_{\text{far}}]$ and projects both endpoints.
    [[nodiscard]] std::optional<std::pair<ImVec2, ImVec2>> clip_and_project_camera_segment(
        const utils::Position3d& a_cam,
        const utils::Position3d& b_cam
    ) const noexcept;

    // Clips a 3D line segment in vehicle coordinates against $[z_{\text{near}}, z_{\text{far}}]$ and projects both endpoints.
    [[nodiscard]] std::optional<std::pair<ImVec2, ImVec2>> clip_and_project_vehicle_segment(
        const utils::Position3d& a_veh,
        const utils::Position3d& b_veh
    ) const noexcept;

    // Returns the vertical screen Y pixel of the flat-ground horizon line.
    [[nodiscard]] float horizon_screen_y() const noexcept {
        return this->horizon_y_px;
    }

    // Returns the near clipping distance in meters.
    [[nodiscard]] double near_z_m() const noexcept {
        return this->near_clip_m;
    }

    // Returns the far clipping distance in meters.
    [[nodiscard]] double far_z_m() const noexcept {
        return this->far_clip_m;
    }

private:
    ImVec2 canvas_min_px{0.0f, 0.0f};
    ImVec2 canvas_max_px{0.0f, 0.0f};
    float cx_px{0.0f};
    float cy_px{0.0f};
    float focal_px{1.0f};
    float horizon_y_px{0.0f};
    double near_clip_m{0.25};
    double far_clip_m{72.0};
    geometry::Pose2d world_from_veh{geometry::Pose2d::identity()};
    geometry::CameraToVehicleTransform cam_to_veh{};
};

// Interactive toggle state for the 3D track panel.
struct Track3dDisplayOptions {
    bool show_global_cones{true};
    bool show_local_cones{true};
    bool show_ellipses{true};
    bool show_track{true};
    bool show_labels{false};
};

// Renders the 3D perspective track view from a rigid follow camera tracking the ego vehicle,
// displaying the world metric grid, trajectory, global cone landmarks, local cone tracks, and $2\sigma$ uncertainty ellipses.
void draw_track_3d_panel(
    const char* panel_id,
    const char* title,
    const std::vector<tracking::ConeTrack>& local_tracks,
    const SlamSnapshot& slam_snapshot,
    ImVec2 panel_size,
    Track3dDisplayOptions& options
);

} // namespace ui

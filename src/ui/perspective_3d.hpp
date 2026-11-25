#pragma once

#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

#include <Eigen/Core>
#include <imgui.h>

#include "geometry/frames.hpp"
#include "mapping/local_cone_mapper.hpp"
#include "perception/cone_detector.hpp"
#include "planning/track_reconstructor.hpp"
#include "utils/quantities.hpp"

namespace ui {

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

// Perspective 3D pinhole viewport transforming world ($\mathcal{F}_w$) and vehicle ($\mathcal{F}_v$) points into
// camera optical coordinates ($\mathcal{F}_c$) and projecting them onto ImGui screen pixels.
class PerspectiveViewport {
public:
    // Constructs a 3rd-person chase camera viewport centered on [canvas_min, canvas_max].
    [[nodiscard]] static PerspectiveViewport from_chase_camera(
        ImVec2 canvas_min,
        ImVec2 canvas_max,
        const geometry::Pose2d& world_from_vehicle,
        const ChaseCameraConfig& config = {}
    ) noexcept;

    // Constructs a 1st-person calibrated camera viewport mapped onto an aspect-fitted video rectangle [image_min, image_max].
    [[nodiscard]] static PerspectiveViewport from_calibrated_camera(
        ImVec2 image_min,
        ImVec2 image_max,
        int32_t texture_width,
        int32_t texture_height,
        const geometry::Pose2d& world_from_vehicle,
        const mapping::CameraCalibration& calibration,
        utils::Length near_clip_z = utils::length(0.20),
        utils::Length far_clip_z = utils::length(60.0)
    ) noexcept;

    // Transforms a 2D world position $(X_w, Y_w)$ at height $Z_w$ into the vehicle frame $\mathcal{F}_v$.
    [[nodiscard]] utils::Position3d world_to_vehicle(
        const utils::Position2d& world_xy,
        utils::Length z = utils::length(0.0)
    ) const noexcept;

    // Transforms a 3D point in the vehicle frame $\mathcal{F}_v$ into the camera optical frame $\mathcal{F}_c$.
    [[nodiscard]] utils::Position3d vehicle_to_camera(
        const utils::Position3d& point_veh
    ) const noexcept;

    // Transforms a 2D world position $(X_w, Y_w)$ at height $Z_w$ directly into the camera optical frame $\mathcal{F}_c$.
    [[nodiscard]] utils::Position3d world_to_camera(
        const utils::Position2d& world_xy,
        utils::Length z = utils::length(0.0)
    ) const noexcept;

    // Projects a 3D point in the camera optical frame $\mathcal{F}_c$ to screen coordinates $(u, v)$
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

    // Returns true if screen point pt lies within margin_px of the viewport rectangle.
    [[nodiscard]] bool is_near_canvas(ImVec2 pt, float margin_px = 0.0f) const noexcept;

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

    [[nodiscard]] ImVec2 canvas_min() const noexcept {
        return this->canvas_min_px;
    }

    [[nodiscard]] ImVec2 canvas_max() const noexcept {
        return this->canvas_max_px;
    }

private:
    PerspectiveViewport(
        ImVec2 canvas_min,
        ImVec2 canvas_max,
        float fx_px,
        float fy_px,
        float cx_px,
        float cy_px,
        double near_clip_m,
        double far_clip_m,
        const geometry::Pose2d& world_from_vehicle,
        const geometry::CameraToVehicleTransform& cam_to_veh
    ) noexcept;

    ImVec2 canvas_min_px{0.0f, 0.0f};
    ImVec2 canvas_max_px{0.0f, 0.0f};
    float fx_px{1.0f};
    float fy_px{1.0f};
    float cx_px{0.0f};
    float cy_px{0.0f};
    float horizon_y_px{0.0f};
    double near_clip_m{0.25};
    double far_clip_m{72.0};
    geometry::Pose2d world_from_veh{geometry::Pose2d::identity()};
    geometry::CameraToVehicleTransform cam_to_veh{};
};

// Styling parameters for depth-faded 3D ground segments (with optional dark outline for video readability).
struct GroundSegmentStyle {
    perception::RgbColor rgb{255, 255, 255};
    uint8_t base_alpha{235};
    float width_px{2.0f};
    double far_fade_strength{0.65};
    double min_fade{0.25};
    bool draw_dark_outline{false};
    float outline_extra_px{1.8f};
    uint8_t outline_alpha{150};
};

// Scales an RGB triplet by a brightness multiplier $b \in [0, 1.5]$ and packs into ImU32.
[[nodiscard]] ImU32 scale_rgb(
    perception::RgbColor rgb,
    double brightness,
    uint8_t alpha = 255
) noexcept;

// Clips a closed 3D polygon in camera coordinates against $Z_c \ge z_{\text{near}}$ (Sutherland-Hodgman),
// projects vertices to screen space, and renders both its translucent fill and outline.
void draw_clipped_camera_polygon(
    ImDrawList* draw_list,
    const PerspectiveViewport& viewport,
    const std::vector<Eigen::Vector3d>& poly_cam,
    ImU32 fill_col,
    ImU32 stroke_col,
    float stroke_width
);

// Projects and draws a single depth-faded 3D ground segment between two world points at height z_offset.
void draw_world_ground_segment(
    ImDrawList* draw_list,
    const PerspectiveViewport& viewport,
    const utils::Position2d& w0,
    const utils::Position2d& w1,
    utils::Length z_offset,
    const GroundSegmentStyle& style
);

// Renders ordered Left (Blue) and Right (Yellow) reconstructed track boundaries on the 3D ground plane,
// using smooth $C^2$ corridor splines when available (with optional raw point-to-point chord overlay).
void draw_track_boundaries_3d(
    ImDrawList* draw_list,
    const PerspectiveViewport& viewport,
    const planning::TrackReconstructionResult& recon,
    utils::Length z_offset = utils::length(0.015),
    float width_px = 2.4f,
    bool draw_dark_outline = false,
    bool use_spline_boundaries = true,
    bool show_raw_cone_chords = false
);

// Renders the fitted smooth centerline cubic spline and 3D directional heading chevrons on the ground plane.
void draw_track_spline_3d(
    ImDrawList* draw_list,
    const PerspectiveViewport& viewport,
    const planning::TrackReconstructionResult& recon,
    utils::Length z_offset = utils::length(0.022),
    bool draw_dark_outline = false
);

} // namespace ui
